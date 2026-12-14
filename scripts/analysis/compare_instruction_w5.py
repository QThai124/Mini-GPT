"""Lock the fixed checkpoints, then score the single w5 test pass against the rule written in advance.

lock:    python -m scripts.analysis.compare_instruction_w5 lock --manifest M --checkpoint A1=path A2=path D=path --output LOCK
compare: python -m scripts.analysis.compare_instruction_w5 compare --lock LOCK --eval A1=a1.json A2=a2.json D=d.json --output RESULT

Rule, written before any w5 test generation; A1 and A2 are each compared with D and each must pass:
- R1: reading_pair and reading_lead pooled, token F1 paired-bootstrap 95 % lower bound > 0;
- R1L: reading_lead alone, lower bound > -0.03;
- R2: known, lower bound > -0.03;
- R3: pretrain, lower bound > -0.03;
- R4: in every scored group no replacement characters, an EOS rate of at least 0.95 and a mean word-trigram
  repeat no more than D's + 0.02.
A2 is the checkpoint to deploy if every rule passes: it had the higher validation score, locked before w4.
Exact match, the definition-category match, each reading format apart, the known group split by v4 training
exposure and the unanswerable answers are reported only.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from evaluate.wiki_review import paired_bootstrap
from scripts.analysis.compare_instruction_w4 import METRICS, item_scores, pairs
from train.common import file_hash, read_json, write_json

EXPECTED = {
    'A1': 'd2b3221c2de2477e777f799605a7fe4bce6c92607a2a68c42a136f555cced7af',
    'A2': '04e41c303ad71d212514acd999f35cc7ec02c8ef7d2eb82d8b19ba2d42c509bc',
    'D': '97023fb201cb2917aa0a68cb70ea95c15d5afeec411902affff16e8bf23849ce',
}
CANDIDATES = ('A1', 'A2')
REFERENCE = 'D'
DEPLOY = 'A2'
SCORED = ('reading_pair', 'reading_lead', 'known', 'pretrain')
MARGIN = -0.03
EOS_FLOOR = 0.95
REPEAT_SLACK = 0.02
RULE = {
    'R1': 'reading_pair + reading_lead token F1, candidate - D: 95% lower bound > 0',
    'R1L': f'reading_lead token F1, candidate - D: lower bound > {MARGIN}',
    'R2': f'known token F1, candidate - D: lower bound > {MARGIN}',
    'R3': f'pretrain token F1, candidate - D: lower bound > {MARGIN}',
    'R4': f'every scored group: no replacement characters, EOS rate >= {EOS_FLOOR}, '
    f'mean trigram repeat <= D + {REPEAT_SLACK}',
    'scope': 'each of A1 and A2 against D; deploy A2 only if all pass',
    'bootstrap': '10000 resamples of items, seed 0',
}


def lock(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    found = pairs(a.checkpoint)
    if set(found) != set(EXPECTED):
        raise ValueError(f'Expected checkpoints {sorted(EXPECTED)}, got {sorted(found)}')
    checkpoints = {}
    for label, path in found.items():
        sha = file_hash(path)
        if sha != EXPECTED[label]:
            raise ValueError(f'{label} is not the checkpoint fixed in the rule')
        checkpoints[label] = {'checkpoint': str(path), 'sha256': sha}
    record = {
        'created': datetime.now(timezone.utc).isoformat(),
        'manifest': str(a.manifest),
        'manifest_sha256': file_hash(a.manifest),
        'checkpoints': checkpoints,
        'test_checkpoint_sha256': sorted(EXPECTED.values()),
        'candidates': list(CANDIDATES),
        'reference': REFERENCE,
        'deploy_if_passed': DEPLOY,
        'rule': RULE,
        'test_generated_before_lock': False,
    }
    write_json(a.output, record)
    print(a.output, record['test_checkpoint_sha256'])


def behaviour(rows):
    """{suite: {'eos_rate', 'replacement_characters', 'trigram_repeat'}} over scored rows."""
    out = {}
    for suite in SCORED:
        scored = [r for r in rows if r['suite'] == suite and r['scores'] is not None]
        out[suite] = {
            'eos_rate': sum(r['stop'] == 'eos' for r in scored) / len(scored),
            'replacement_characters': sum(r['scores']['replacement_characters'] for r in scored),
            'trigram_repeat': sum(r['scores']['word_trigram_repeat'] for r in scored) / len(scored),
        }
    return out


def compare(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    record = read_json(a.lock)
    if file_hash(record['manifest']) != record['manifest_sha256']:
        raise ValueError('Manifest changed after lock')
    manifest = read_json(record['manifest'])
    scores, rows, files = {}, {}, {}
    for label, path in pairs(a.eval).items():
        result = read_json(path)
        if (
            result['split'] != 'test'
            or result['checkpoint_sha256'] != record['checkpoints'][label]['sha256']
            or result['manifest_sha256'] != record['manifest_sha256']
        ):
            raise ValueError(f'{label}: evaluation does not match the lock')
        scores[label], rows[label] = item_scores(result), result['results']
        files[label] = {'file': str(path), 'sha256': file_hash(path)}
        for suite in SCORED:
            if len(scores[label].get(suite, {})) != manifest['evaluation']['test_' + suite]['examples']:
                raise ValueError(f'{label}: {suite} is incomplete')
    if set(EXPECTED) - scores.keys():
        raise ValueError('Every locked model needs its test evaluation')

    def pooled(label, metric):
        return {
            f'{suite}|{key}': value[metric]
            for suite in ('reading_pair', 'reading_lead')
            for key, value in scores[label][suite].items()
        }

    def diff(first, second, suite, metric):
        if suite == 'reading':
            left, right = pooled(first, metric), pooled(second, metric)
        else:
            left = {k: v[metric] for k, v in scores[first][suite].items()}
            right = {k: v[metric] for k, v in scores[second][suite].items()}
        shared = {k for k in left.keys() & right.keys() if left[k] is not None and right[k] is not None}
        return paired_bootstrap({k: left[k] for k in shared}, {k: right[k] for k in shared})

    means = {}
    for label in EXPECTED:
        for suite in SCORED + ('reading',):
            for metric in METRICS:
                values = (
                    list(pooled(label, metric).values())
                    if suite == 'reading'
                    else [v[metric] for v in scores[label][suite].values()]
                )
                values = [v for v in values if v is not None]
                means.setdefault(label, {}).setdefault(suite, {})[metric] = (
                    sum(values) / len(values) if values else None
                )
    comparisons = {
        f'{c}-{REFERENCE}|{suite}|{metric}': diff(c, REFERENCE, suite, metric)
        for c in CANDIDATES
        for suite in SCORED + ('reading',)
        for metric in METRICS
    }
    comparisons.update(
        {f'A1-A2|{suite}|token_f1': diff('A1', 'A2', suite, 'token_f1') for suite in SCORED + ('reading',)}
    )
    habits = {label: behaviour(rows[label]) for label in EXPECTED}

    by_candidate = {}
    for c in CANDIDATES:
        low = lambda suite: comparisons[f'{c}-{REFERENCE}|{suite}|token_f1']['low']
        r4 = all(
            habits[c][s]['replacement_characters'] == 0
            and habits[c][s]['eos_rate'] >= EOS_FLOOR
            and habits[c][s]['trigram_repeat'] <= habits[REFERENCE][s]['trigram_repeat'] + REPEAT_SLACK
            for s in SCORED
        )
        by_candidate[c] = {
            'R1': low('reading') > 0,
            'R1L': low('reading_lead') > MARGIN,
            'R2': low('known') > MARGIN,
            'R3': low('pretrain') > MARGIN,
            'R4': r4,
        }
    gate = {rule: all(by_candidate[c][rule] for c in CANDIDATES) for rule in ('R1', 'R1L', 'R2', 'R3', 'R4')}
    gate['by_candidate'] = by_candidate
    gate['passed'] = all(gate[rule] for rule in ('R1', 'R1L', 'R2', 'R3', 'R4'))
    gate['deploy'] = DEPLOY if gate['passed'] else None

    exposure = {}
    for label in EXPECTED:
        for flag in (True, False):
            picked = [
                r['scores']['token_f1'] for r in rows[label] if r['suite'] == 'known' and r['in_v4_train'] is flag
            ]
            exposure.setdefault(label, {})['in_v4_train' if flag else 'not_in_v4_train'] = {
                'items': len(picked),
                'token_f1': sum(picked) / len(picked) if picked else None,
            }
    same = {}
    for suite in SCORED + ('unanswerable',):
        first = [r['prediction'] for r in rows['A1'] if r['suite'] == suite]
        second = [r['prediction'] for r in rows['A2'] if r['suite'] == suite]
        same[suite] = sum(x == y for x, y in zip(first, second)) / len(first) if first else None
    write_json(
        a.output,
        {
            'created': datetime.now(timezone.utc).isoformat(),
            'lock_sha256': file_hash(a.lock),
            'evaluations': files,
            'means': means,
            'comparisons': comparisons,
            'behaviour': habits,
            'gate': gate,
            'known_by_v4_exposure': exposure,
            'identical_A1_A2_answers': same,
            'limitations': 'Token F1 and the category rule are lexical; they do not verify facts. References are '
            'Wikipedia first definitions; no human grading. Unanswerable answers are not scored.',
        },
    )
    print(gate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    l = sub.add_parser('lock')
    l.add_argument('--manifest', type=Path, required=True)
    l.add_argument('--checkpoint', nargs='+', required=True, help='LABEL=checkpoint for A1, A2 and D')
    l.add_argument('--output', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('--lock', type=Path, required=True)
    c.add_argument('--eval', nargs='+', required=True, help='LABEL=test evaluation JSON')
    c.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    (lock if a.command == 'lock' else compare)(a)


if __name__ == '__main__':
    main()

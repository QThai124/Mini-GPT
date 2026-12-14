"""Lock the compared instruction checkpoints, then score the one test pass against the locked rule.

lock:    python -m scripts.analysis.compare_instruction_w4 lock --manifest M --run A1=runs/.../A-s3101 ... --checkpoint D=path --output LOCK
compare: python -m scripts.analysis.compare_instruction_w4 compare --lock LOCK --eval A1=a1-test.json ... --output RESULT

Rule, written before any test generation:
- G1: for each candidate seed, candidate - reference token F1 on the pretrain group has a paired-bootstrap
  95 % lower bound above 0;
- G2: for each candidate seed, candidate - reference token F1 on the known and reading groups has a lower
  bound above -0.03.
Exact match, the definition-category match, the v4only group and candidate - control are reported only.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from evaluate.instruction import category_match
from evaluate.wiki_review import paired_bootstrap
from train.common import file_hash, read_json, write_json

SUITES = ('known', 'reading', 'pretrain', 'v4only')
METRICS = ('token_f1', 'exact_match', 'category_match')
G2_FLOOR = -0.03


def pairs(values):
    out = {}
    for value in values:
        label, _, path = value.partition('=')
        if not label or not path:
            raise ValueError(f'Expected LABEL=PATH, got {value}')
        if label in out:
            raise ValueError(f'Duplicate label {label}')
        out[label] = Path(path)
    return out


def lock(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest_sha = file_hash(a.manifest)
    checkpoints = {}
    for label, folder in pairs(a.run).items():
        selection = read_json(folder / 'selection-lock.json')
        if selection['manifest_sha256'] != manifest_sha:
            raise ValueError(f'{label} was selected under another manifest')
        path = Path(selection['selected']['checkpoint'])
        if file_hash(path) != selection['selected']['sha256']:
            raise ValueError(f'{label} checkpoint changed after selection')
        checkpoints[label] = {
            'checkpoint': str(path),
            'sha256': selection['selected']['sha256'],
            'selected': selection['selected']['label'],
            'validation_score': selection['selected']['score'],
            'stop_reason': selection['stop_reason'],
            'selection_lock_sha256': file_hash(folder / 'selection-lock.json'),
        }
    for label, path in pairs(a.checkpoint).items():
        if label in checkpoints:
            raise ValueError(f'Duplicate label {label}')
        checkpoints[label] = {'checkpoint': str(path), 'sha256': file_hash(path), 'selected': 'fixed reference'}
    record = {
        'created': datetime.now(timezone.utc).isoformat(),
        'manifest': str(a.manifest),
        'manifest_sha256': manifest_sha,
        'checkpoints': checkpoints,
        'test_checkpoint_sha256': sorted({c['sha256'] for c in checkpoints.values()}),
        'candidates': a.candidates,
        'control': a.control,
        'reference': a.reference,
        'rule': {
            'G1': 'candidate - reference token F1 on pretrain: 95% lower bound > 0 for every candidate',
            'G2': f'candidate - reference token F1 on known and reading: 95% lower bound > {G2_FLOOR} for every candidate',
            'bootstrap': '10000 resamples of items, seed 0',
            'reported_only': 'exact match, category match, v4only, candidate - control',
        },
        'test_generated_before_lock': False,
    }
    missing = set(a.candidates + [a.control, a.reference]) - checkpoints.keys()
    if missing:
        raise ValueError(f'Unknown labels {sorted(missing)}')
    write_json(a.output, record)
    print(a.output, record['test_checkpoint_sha256'])


def item_scores(result):
    """{suite: {key: {metric: value}}} for scored items of one evaluation file."""
    out = {}
    for row in result['results']:
        if row['scores'] is None:
            continue
        key = f"{row['article_id']}|{row['question_template']}"
        values = {
            'token_f1': row['scores']['token_f1'],
            'exact_match': row['scores']['exact_match'],
            'category_match': category_match(row['prediction'], row['response']),
        }
        out.setdefault(row['suite'], {})[key] = values
    return out


def compare(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    record = read_json(a.lock)
    if file_hash(record['manifest']) != record['manifest_sha256']:
        raise ValueError('Manifest changed after lock')
    scores, answers = {}, {}
    for label, path in pairs(a.eval).items():
        result = read_json(path)
        expected = record['checkpoints'][label]['sha256']
        if (
            result['split'] != 'test'
            or result['checkpoint_sha256'] != expected
            or result['manifest_sha256'] != record['manifest_sha256']
        ):
            raise ValueError(f'{label}: evaluation does not match the lock')
        scores[label] = item_scores(result)
        answers[label] = {'file': str(path), 'sha256': file_hash(path)}
    labels = record['candidates'] + [record['control'], record['reference']]
    if set(labels) - scores.keys():
        raise ValueError('Every locked model needs its test evaluation')

    means = {}
    for label in labels:
        for suite in SUITES:
            rows = scores[label].get(suite, {})
            for metric in METRICS:
                values = [v[metric] for v in rows.values() if v[metric] is not None]
                means.setdefault(label, {}).setdefault(suite, {})[metric] = (
                    sum(values) / len(values) if values else None
                )
            means[label][suite]['items'] = len(rows)

    def diff(first, second, suite, metric):
        left = {k: v[metric] for k, v in scores[first][suite].items() if v[metric] is not None}
        right = {k: v[metric] for k, v in scores[second][suite].items() if v[metric] is not None}
        shared = left.keys() & right.keys()
        return paired_bootstrap({k: left[k] for k in shared}, {k: right[k] for k in shared})

    comparisons = {}
    for candidate in record['candidates']:
        for other in (record['reference'], record['control']):
            for suite in SUITES:
                for metric in METRICS:
                    comparisons[f'{candidate}-{other}|{suite}|{metric}'] = diff(candidate, other, suite, metric)
    reference = record['reference']
    g1 = {c: comparisons[f'{c}-{reference}|pretrain|token_f1']['low'] > 0 for c in record['candidates']}
    g2 = {
        c: all(comparisons[f'{c}-{reference}|{s}|token_f1']['low'] > G2_FLOOR for s in ('known', 'reading'))
        for c in record['candidates']
    }
    gate = {'G1': all(g1.values()), 'G2': all(g2.values()), 'G1_by_candidate': g1, 'G2_by_candidate': g2}
    gate['passed'] = gate['G1'] and gate['G2']
    write_json(
        a.output,
        {
            'created': datetime.now(timezone.utc).isoformat(),
            'lock_sha256': file_hash(a.lock),
            'evaluations': answers,
            'means': means,
            'comparisons': comparisons,
            'gate': gate,
            'limitations': 'Token F1 and the category rule are lexical; they do not verify facts. '
            'Definitions come from Wikipedia first sentences; no human grading.',
        },
    )
    print(gate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    l = sub.add_parser('lock')
    l.add_argument('--manifest', type=Path, required=True)
    l.add_argument('--run', nargs='+', default=[], help='LABEL=run folder holding selection-lock.json')
    l.add_argument('--checkpoint', nargs='*', default=[], help='LABEL=fixed checkpoint compared as is')
    l.add_argument('--candidates', nargs='+', required=True)
    l.add_argument('--control', required=True)
    l.add_argument('--reference', required=True)
    l.add_argument('--output', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('--lock', type=Path, required=True)
    c.add_argument('--eval', nargs='+', required=True, help='LABEL=test evaluation JSON')
    c.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    (lock if a.command == 'lock' else compare)(a)


if __name__ == '__main__':
    main()

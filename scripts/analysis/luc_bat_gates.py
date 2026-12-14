"""Gates G1 and G2 of the lục bát experiment from saved generation results.

Inputs are outputs of ``scripts.analysis.luc_bat_generate`` with the sampling profile:
one file for GPT-L without fine-tuning, and one file per training seed for the
fine-tuned GPT-L and LSTM, in the same seed order.

* G1: fine-tuned GPT-L against GPT-L without fine-tuning.
* G2: fine-tuned GPT-L against fine-tuned LSTM, when LSTM results are given.

A prompt's score is its primary score averaged over the training seeds. The
difference of means gets a 95% interval from a paired bootstrap over prompts
(10,000 resamples, seed 0). A gate passes when the lower bound is above zero
and every seed alone gives a positive difference; G2 is reported as worse when
the upper bound is below zero and every seed gives a negative difference, and
as not distinguishable otherwise. Gates are defined on the test split; other
splits need ``--reference`` and are marked as reference only.

``--exclude`` names a JSON file with a list of stanza ids (or an object whose
``flagged_test_stanzas`` holds one). Those prompts are dropped before every
mean, interval and per-seed difference, for a secondary analysis on a subset.
"""

import argparse
import json
from pathlib import Path

from scripts.analysis.luc_bat_generate import paired_bootstrap
from train.common import file_hash

RESAMPLES = 10000
SEED = 0


def load(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data['profile'] != 'sampling':
        raise ValueError(f'{path}: gates use the sampling profile, found {data["profile"]}')
    if data.get('limit') is not None:
        raise ValueError(f'{path}: scored on a subset ({data["limit"]} stanzas)')
    return {
        'path': Path(path).as_posix(),
        'sha256': file_hash(path),
        'split': data['split'],
        'split_sha256': data['split_sha256'],
        'checkpoint_sha256': data['checkpoint_sha256'],
        'primary': data['summary']['primary'],
        'per_prompt': data['summary']['per_prompt'],
    }


def drop(run, excluded):
    """``run`` without the excluded prompts; its primary becomes the mean of the rest."""
    if not excluded:
        return run
    missing = set(excluded) - run['per_prompt'].keys()
    if missing:
        raise ValueError(f"Excluded ids not in {run['path']}: {sorted(missing)[:3]}")
    kept = {key: value for key, value in run['per_prompt'].items() if key not in excluded}
    return {**run, 'per_prompt': kept, 'primary': sum(kept.values()) / len(kept)}


def seed_mean(runs):
    keys = runs[0]['per_prompt'].keys()
    if any(run['per_prompt'].keys() != keys for run in runs):
        raise ValueError('Runs cover different prompts')
    return {key: sum(run['per_prompt'][key] for run in runs) / len(runs) for key in keys}


def compare(first, second):
    """first, second: lists of runs; a single run is reused against every seed."""
    pairs = list(zip(first, second if len(second) == len(first) else second * len(first)))
    interval = paired_bootstrap(seed_mean(first), seed_mean(second), resamples=RESAMPLES, seed=SEED)
    per_seed = [a['primary'] - b['primary'] for a, b in pairs]
    if interval['low'] > 0 and all(d > 0 for d in per_seed):
        verdict = 'better'
    elif interval['high'] < 0 and all(d < 0 for d in per_seed):
        verdict = 'worse'
    else:
        verdict = 'not_distinguishable'
    return {**interval, 'per_seed_difference': per_seed, 'verdict': verdict}


def gates(base, gpt, lstm=(), excluded=()):
    """G1 always; G2 only when LSTM results are given."""
    excluded = set(excluded)
    base, gpt, lstm = drop(base, excluded), [drop(r, excluded) for r in gpt], [drop(r, excluded) for r in lstm]
    runs = [base, *gpt, *lstm]
    if len({(run['split'], run['split_sha256']) for run in runs}) != 1:
        raise ValueError('All results must come from the same split file')
    if lstm and len(gpt) != len(lstm):
        raise ValueError('GPT and LSTM need the same number of training seeds')
    g1 = compare(gpt, [base])
    return {
        'split': base['split'],
        'prompts': len(base['per_prompt']),
        'excluded': sorted(excluded),
        'primary': {
            'gpt_base': base['primary'],
            'gpt_finetuned': [r['primary'] for r in gpt],
            'lstm_finetuned': [r['primary'] for r in lstm],
        },
        'G1': {**g1, 'passed': g1['verdict'] == 'better'},
        'G2': compare(gpt, lstm) if lstm else None,
        'sources': [{key: run[key] for key in ('path', 'sha256', 'checkpoint_sha256')} for run in runs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--base', type=Path, required=True, help='GPT-L without fine-tuning')
    parser.add_argument('--gpt', type=Path, nargs='+', required=True, help='Fine-tuned GPT-L, one file per seed')
    parser.add_argument(
        '--lstm',
        type=Path,
        nargs='+',
        default=[],
        help='Fine-tuned LSTM, same seed order; without it only G1 is computed',
    )
    parser.add_argument('--reference', action='store_true', help='Allow a split other than test')
    parser.add_argument('--exclude', type=Path, help='JSON list of stanza ids to leave out (secondary analysis)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f'{args.output} exists; choose a new output path')
    excluded = []
    if args.exclude:
        listed = json.loads(args.exclude.read_text(encoding='utf-8'))
        excluded = listed['flagged_test_stanzas'] if isinstance(listed, dict) else listed
    result = gates(load(args.base), [load(p) for p in args.gpt], [load(p) for p in args.lstm], excluded)
    if args.exclude:
        result['exclude_file'] = {'path': args.exclude.as_posix(), 'sha256': file_hash(args.exclude)}
    if result['split'] != 'test' and not args.reference:
        raise SystemExit('Gates are defined on test; pass --reference for another split')
    result['reference_only'] = result['split'] != 'test'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('split', 'primary', 'G1', 'G2')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

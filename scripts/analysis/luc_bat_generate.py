"""Generate the 8-syllable line for each held-out lục bát stanza and score it.

The prompt is the 6-syllable line followed by a line break, after <bos>, the
same prefix the model sees in training. The 8-syllable line is the first
non-empty line of the continuation. Decoding profiles are fixed:

* ``sampling``: temperature 0.8, top-k 40, three samples with seeds 2026-2028;
* ``greedy``: one greedy sample, reported alongside.

The primary score of a sample is ``passed`` and not a copy of a training line;
a prompt's score is the mean over its samples. ``paired_bootstrap`` compares
two runs on the same prompts.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from evaluate.luc_bat import check_couplet, eight_from_continuation, normalize_line
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, resolve_device

SAMPLE_SEEDS = (2026, 2027, 2028)
PROFILES = {
    'sampling': {'temperature': 0.8, 'top_k': 40, 'top_p': 1.0},
    'greedy': {'greedy': True},
}
MAX_NEW_TOKENS = 24


def generation_configs(profile, context_length):
    seeds = SAMPLE_SEEDS if profile == 'sampling' else SAMPLE_SEEDS[:1]
    return [
        GenerationConfig(
            max_new_tokens=MAX_NEW_TOKENS,
            context_length=context_length,
            seed=seed,
            repetition_penalty=1.0,
            valid_utf8=True,
            use_kv_cache=False,
            **PROFILES[profile],
        )
        for seed in seeds
    ]


def stanzas(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            six, eight = row['text'].split('\n')
            rows.append({'id': row['id'], 'six': six, 'eight': eight})
    return rows


def score(rows, training_lines):
    """Add form checks to generated rows and summarise them per prompt."""
    known = {normalize_line(line) for line in training_lines}
    for row in rows:
        row['generated_eight'] = eight_from_continuation(row['continuation'])
        row.update(check_couplet(row['six'], row['generated_eight']))
        row['copied'] = normalize_line(row['generated_eight']) in known
        row['primary'] = row['passed'] and not row['copied']
    per_prompt = {}
    for row in rows:
        per_prompt.setdefault(row['id'], []).append(row['primary'])
    prompts = {key: sum(values) / len(values) for key, values in per_prompt.items()}
    rate = lambda key: sum(r[key] for r in rows) / len(rows)
    return {
        'prompts': len(prompts),
        'samples': len(rows),
        'primary': sum(prompts.values()) / len(prompts),
        **{key: rate(key) for key in ('length_ok', 'tones_ok', 'rhyme_strict', 'rhyme_lenient', 'passed', 'copied')},
        'malformed_samples': sum(bool(r['malformed']) for r in rows),
        'per_prompt': prompts,
    }


def paired_bootstrap(first, second, resamples=10000, seed=0):
    """Mean difference first - second over shared prompts with a 95%
    percentile interval from resampling prompts."""
    keys = sorted(first)
    if set(keys) != set(second):
        raise ValueError('Runs must cover the same prompts')
    differences = [first[k] - second[k] for k in keys]
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(differences) for _ in differences) / len(differences) for _ in range(resamples))
    return {
        'difference': sum(differences) / len(differences),
        'low': means[int(0.025 * resamples)],
        'high': means[int(0.975 * resamples) - 1],
        'prompts': len(keys),
        'resamples': resamples,
        'seed': seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--checkpoint', type=Path, required=True, help='Training checkpoint or bundle model.pt')
    parser.add_argument('--manifest', type=Path, default=Path('datasets/luc-bat-20261202/prepared/manifest.json'))
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--open-test', action='store_true', help='Required for the test split')
    parser.add_argument('--profile', choices=sorted(PROFILES), default='sampling')
    parser.add_argument('--limit', type=int, help='First N stanzas only, for a mechanism check')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.split == 'test' and not args.open_test:
        raise SystemExit('The test split needs --open-test')
    if args.output.exists():
        raise SystemExit(f'{args.output} exists; choose a new output path')
    manifest = read_json(args.manifest)
    tokenizer_info = manifest['tokenizer']
    split = manifest['split']['files'][args.split]
    for path, digest in (
        (tokenizer_info['file'], tokenizer_info['sha256']),
        (split['file'], split['sha256']),
        (manifest['split']['files']['train']['file'], manifest['split']['files']['train']['sha256']),
    ):
        if file_hash(path) != digest:
            raise SystemExit(f'Checksum differs: {path}')
    saved = load_checkpoint(args.checkpoint)
    if saved['provenance']['tokenizer_sha256'] != tokenizer_info['sha256']:
        raise SystemExit('Model and tokenizer differ')
    device = resolve_device(args.device)
    model = create_model(saved['model_config']).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    tokenizer = load_text_tokenizer(tokenizer_info['file'], expected_sha256=tokenizer_info['sha256'])
    special = tokenizer_info['special_token_ids']
    context = manifest['batch_contract']['context_length']
    configs = generation_configs(args.profile, context)
    held_out = stanzas(split['file'])[: args.limit]
    training_lines = [
        line for row in stanzas(manifest['split']['files']['train']['file']) for line in (row['six'], row['eight'])
    ]
    rows = []
    with torch.inference_mode():
        for stanza in held_out:
            prompt = stanza['six'] + '\n'
            for config in configs:
                result = generate(model, tokenizer, prompt, config, special_ids=special, device=device)
                rows.append(
                    {
                        'id': stanza['id'],
                        'six': stanza['six'],
                        'real_eight': stanza['eight'],
                        'sample_seed': config.seed,
                        'prompt': prompt,
                        'continuation': result['continuation'],
                        'stop': result['stop'],
                    }
                )
    summary = score(rows, training_lines)
    output = {
        'checkpoint': args.checkpoint.as_posix(),
        'checkpoint_sha256': file_hash(args.checkpoint),
        'model_config': saved['model_config'],
        'manifest_sha256': file_hash(args.manifest),
        'split': args.split,
        'split_sha256': split['sha256'],
        'limit': args.limit,
        'profile': args.profile,
        'generation': [asdict(c) for c in configs],
        'summary': summary,
        'rows': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_prompt'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

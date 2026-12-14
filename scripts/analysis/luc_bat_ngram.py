"""Frozen W2 bigram categorical baseline; validation by default, no test tuning."""

import argparse
from pathlib import Path

from data.ngram_baseline import NGram
from data.vi_tokenizer import load_text_tokenizer
from scripts.analysis.luc_bat_generate import MAX_NEW_TOKENS, SAMPLE_SEEDS, score, stanzas
from train.common import file_hash, read_json, write_json


def greedy_generate(model, tokenizer, prompt, special_ids):
    """Auxiliary argmax of the same bigram distribution; never select it on val."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    bos, eos, pad = (special_ids[k] for k in ('<bos>', '<eos>', '<pad>'))
    if set(prompt_ids) & {bos, eos, pad}:
        raise ValueError('Prompt must encode as ordinary text')
    previous = prompt_ids[-1] if prompt_ids else bos
    generated, stop = [], 'max_new_tokens'
    for _ in range(MAX_NEW_TOKENS):
        previous = max(
            (t for t in range(model.vocab_size) if t not in (bos, pad)), key=lambda t: model.probability(previous, t)
        )
        if previous == eos:
            stop = 'eos'
            break
        generated.append(previous)
    prefix = tokenizer.decode(prompt_ids)
    text = tokenizer.decode(prompt_ids + generated)
    if not text.startswith(prefix):
        raise ValueError('Decoded generation did not preserve prompt')
    return {
        'prompt': prompt,
        'seed': SAMPLE_SEEDS[0],
        'stop': stop,
        'new_token_ids': generated,
        'continuation': text[len(prefix) :],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('outputs/luc-bat-baseline-20261202/bigram.json.gz'))
    p.add_argument('--manifest', type=Path, default=Path('datasets/luc-bat-20261202/prepared/manifest.json'))
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--open-test', action='store_true')
    p.add_argument('--profile', choices=('sampling', 'greedy'), default='sampling')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.split == 'test' and not a.open_test:
        raise SystemExit('The test split needs --open-test after all eight neural runs are frozen')
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest = read_json(a.manifest)
    model, provenance = NGram.load(a.model)
    if provenance['manifest_sha256'] != file_hash(a.manifest):
        raise ValueError('Baseline was fitted to a different manifest')
    if (model.k, model.alpha) != (20, 0.1):
        raise ValueError('Expected frozen k=20, alpha=0.1')
    info = manifest['tokenizer']
    if provenance['tokenizer_sha256'] != info['sha256']:
        raise ValueError('Baseline tokenizer differs')
    for split in ('train', a.split):
        record = manifest['split']['files'][split]
        if file_hash(record['file']) != record['sha256']:
            raise ValueError(f'Dataset checksum differs: {split}')
    tokenizer = load_text_tokenizer(info['file'], expected_sha256=info['sha256'])
    train = stanzas(manifest['split']['files']['train']['file'])
    known = [line for row in train for line in (row['six'], row['eight'])]
    rows = []
    for row in stanzas(manifest['split']['files'][a.split]['file']):
        prompt = row['six'] + '\n'
        for seed in SAMPLE_SEEDS if a.profile == 'sampling' else SAMPLE_SEEDS[:1]:
            generated = (
                model.generate(
                    tokenizer, prompt, special_ids=info['special_token_ids'], seed=seed, max_new_tokens=MAX_NEW_TOKENS
                )
                if a.profile == 'sampling'
                else greedy_generate(model, tokenizer, prompt, info['special_token_ids'])
            )
            rows.append(
                {'id': row['id'], 'six': row['six'], 'real_eight': row['eight'], 'sample_seed': seed, **generated}
            )
    summary = score(rows, known)
    write_json(
        a.output,
        {
            'model': a.model.as_posix(),
            'model_sha256': file_hash(a.model),
            'manifest_sha256': file_hash(a.manifest),
            'split': a.split,
            'split_sha256': manifest['split']['files'][a.split]['sha256'],
            'profile': a.profile,
            'sampling': (
                'Native NGram.generate categorical; BOS/PAD masked'
                if a.profile == 'sampling'
                else 'Argmax bigram probabilities; BOS/PAD masked; auxiliary only'
            ),
            'rng': 'python.random.Random per sample seed',
            'valid_utf8': False,
            'temperature': 1.0,
            'top_k': 0,
            'top_p': 1.0,
            'max_new_tokens': MAX_NEW_TOKENS,
            'sample_seeds': SAMPLE_SEEDS if a.profile == 'sampling' else SAMPLE_SEEDS[:1],
            'metric_sha256': file_hash('evaluate/luc_bat.py'),
            'summary': summary,
            'rows': rows,
        },
    )
    print({k: v for k, v in summary.items() if k != 'per_prompt'})


if __name__ == '__main__':
    main()

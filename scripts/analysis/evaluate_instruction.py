"""Generate all locked instruction cases without retrieving external passages."""

import argparse
from pathlib import Path
import time
import torch

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from evaluate.instruction import lexical_scores
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=Path('outputs/instruction-v4/manifest.json'))
    p.add_argument('--split', choices=('val', 'test'), required=True)
    p.add_argument('--selection-lock', type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument(
        '--suites',
        nargs='+',
        default=['known', 'reading'],
        help='Evaluation groups of the manifest, read as <split>_<suite>; known and reading set the selection score',
    )
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    checkpoint_sha = file_hash(a.checkpoint)
    manifest = read_json(a.manifest)
    if a.split == 'test':
        if not a.selection_lock:
            raise ValueError('Test requires a pre-existing selection lock')
        lock = read_json(a.selection_lock)
        if checkpoint_sha not in lock['test_checkpoint_sha256'] or lock['manifest_sha256'] != file_hash(a.manifest):
            raise ValueError('Test checkpoint/manifest not authorized by selection lock')
    torch.set_num_threads(2)
    saved = load_checkpoint(a.checkpoint)
    if saved['provenance']['tokenizer_sha256'] != manifest['tokenizer']['sha256']:
        raise ValueError('Evaluation tokenizer differs from checkpoint')
    model = create_model(saved['model_config'])
    model.load_state_dict(saved['model'])
    model.to(a.device).eval()
    provenance = saved['provenance']
    del saved
    tokenizer = load_text_tokenizer(manifest['tokenizer']['file'], expected_sha256=manifest['tokenizer']['sha256'])
    config = GenerationConfig(max_new_tokens=112, greedy=True, valid_utf8=True, context_length=256)
    results = []
    start = time.perf_counter()
    for kind in a.suites:
        spec = manifest['evaluation'][a.split + '_' + kind]
        if file_hash(spec['file']) != spec['sha256']:
            raise ValueError('Evaluation suite changed')
        cases = read_json(spec['file'])
        for index, item in enumerate(cases):
            answer = generate(
                model,
                tokenizer,
                item['prompt'],
                config,
                special_ids=manifest['tokenizer']['special_token_ids'],
                device=a.device,
            )
            prediction = answer['continuation'].strip()
            # Open questions have no reference: generated and kept for reading, never scored.
            scores = None if item['response'] is None else lexical_scores(prediction, item['response'])
            results.append(
                {
                    **item,
                    'suite': kind,
                    'prediction': prediction,
                    'stop': answer['stop'],
                    'scores': scores,
                    'new_tokens': len(answer['new_token_ids']),
                }
            )
            if (index + 1) % 32 == 0:
                print(kind, index + 1, '/', len(cases), flush=True)
    summaries = {}
    for kind in a.suites:
        rows = [r for r in results if r['suite'] == kind and r['scores'] is not None]
        if not rows:
            continue
        summaries[kind] = {
            'examples': len(rows),
            **{
                key: sum(r['scores'][key] for r in rows) / len(rows)
                for key in ('exact_match', 'token_f1', 'word_trigram_repeat', 'replacement_characters')
            },
            'eos_rate': sum(r['stop'] == 'eos' for r in rows) / len(rows),
        }
    write_json(
        a.output,
        {
            'checkpoint': str(a.checkpoint),
            'checkpoint_sha256': checkpoint_sha,
            'training_provenance': provenance,
            'manifest_sha256': file_hash(a.manifest),
            'split': a.split,
            'seconds': time.perf_counter() - start,
            'summaries': summaries,
            'selection_score': (
                (summaries['known']['token_f1'] + summaries['reading']['token_f1']) / 2
                if {'known', 'reading'} <= summaries.keys()
                else None
            ),
            'limitations': 'Known facts occur in training; questions are held out. Reading supplies two definitions. Lexical F1 is not factual accuracy.',
            'results': results,
        },
    )
    print(summaries, flush=True)


if __name__ == '__main__':
    main()

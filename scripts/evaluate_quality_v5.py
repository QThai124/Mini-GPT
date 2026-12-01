"""Per-task generation audit with strict checkpoint lock before opening test cases."""
import argparse
from collections import defaultdict
from pathlib import Path
import time
import torch

from data.vi_tokenizer import load_text_tokenizer
from data.prepare_quality_v5 import MISSING
from evaluate.batch_generation import greedy_batch
from evaluate.instruction import lexical_scores
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json


def score_answer(prediction, reference, kind):
    score = lexical_scores(prediction, reference)
    if kind in ('arithmetic', 'arithmetic_word', 'copy'):
        # Lexical normalization strips '-' and would otherwise accept 5 for -5.
        score['exact_match'] = float(prediction.strip() == reference.strip())
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('outputs/quality-v5/manifest.json'))
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--selection-lock', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--checkpoint-tokenizer', type=Path,
                        help='Explicit tokenizer file for an older baseline; must match its checkpoint hash')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sha = file_hash(args.checkpoint)
    manifest_sha = file_hash(args.manifest)
    if args.split == 'test':
        if not args.selection_lock:
            raise ValueError('Test requires a selection lock')
        lock = read_json(args.selection_lock)
        if sha not in lock['test_checkpoint_sha256'] or lock['manifest_sha256'] != manifest_sha:
            raise ValueError('Checkpoint/data not authorized for test')
    manifest = read_json(args.manifest)
    spec = manifest['evaluation'][args.split]
    if file_hash(spec['file']) != spec['sha256']:
        raise ValueError('Evaluation file changed')
    cases = read_json(spec['file'])
    torch.set_num_threads(2)
    saved = load_checkpoint(args.checkpoint)
    tokenizer_path = args.checkpoint_tokenizer or Path(manifest['tokenizer']['file'])
    tokenizer_sha = file_hash(tokenizer_path)
    if saved['provenance']['tokenizer_sha256'] != tokenizer_sha:
        raise ValueError('Tokenizer differs')
    config = saved['model_config']
    model = create_model(config)
    model.load_state_dict(saved['model'])
    provenance = saved['provenance']; del saved
    model.to(args.device).eval()
    tokenizer = load_text_tokenizer(tokenizer_path, expected_sha256=tokenizer_sha)
    for case in cases:
        case['prompt_tokens_with_bos'] = len(tokenizer.encode(case['prompt'], add_special_tokens=False).ids) + 1
        case['tokens'] = case['prompt_tokens_with_bos'] + len(tokenizer.encode(case['response'], add_special_tokens=False).ids)
        # A common <=256 FULL-example subset allows paired comparison with v4.
        case['common_context_256'] = case['tokens'] <= 256
    supported = [c for c in cases if c['tokens'] <= config['context_length']]
    supported.sort(key=lambda c: c['prompt_tokens_with_bos'])
    results = []; start = time.perf_counter()
    for offset in range(0, len(supported), args.batch_size):
        batch = supported[offset:offset+args.batch_size]
        predictions = greedy_batch(model, tokenizer, [r['prompt'] for r in batch],
            special_ids=manifest['tokenizer']['special_token_ids'], context_length=config['context_length'],
            max_new_tokens=112, device=args.device)
        for row, answer in zip(batch, predictions):
            prediction = answer['continuation'].strip()
            references = row.get('answers', [row['response']])
            scores = [score_answer(prediction, ref, row['kind']) for ref in references]
            score = max(scores, key=lambda s: (s['token_f1'], s['exact_match']))
            results.append({**row, 'prediction': prediction, 'scores': score,
                'abstained': lexical_scores(prediction, MISSING)['exact_match'] == 1,
                'stop': answer['stop'], 'new_token_ids': answer['new_token_ids']})
        if offset % (args.batch_size*8) == 0:
            print('evaluated', len(results), '/', len(supported), flush=True)
    summaries = {}
    for subset in ('all_supported', 'common_context_256'):
        groups = defaultdict(list)
        for row in results:
            if subset == 'all_supported' or row['common_context_256']:
                groups[row['kind']].append(row)
        summaries[subset] = {}
        for kind, rows in groups.items():
            summaries[subset][kind] = dict(examples=len(rows),
                **{k: sum(r['scores'][k] for r in rows) / len(rows) for k in ('exact_match', 'token_f1', 'word_trigram_repeat', 'replacement_characters')},
                abstention_rate=sum(r['abstained'] for r in rows)/len(rows),
                eos_rate=sum(r['stop'] == 'eos' for r in rows)/len(rows))
    native = summaries['all_supported']
    selection = sum(native[k]['exact_match' if k in ('reading', 'missing', 'arithmetic', 'arithmetic_word', 'format', 'copy') else 'token_f1']
                    for k in native) / len(native)
    write_json(args.output, dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha,
        manifest_sha256=manifest_sha, split=args.split, training_provenance=provenance,
        model_config=config, evaluation_tokenizer_sha256=tokenizer_sha, seconds=time.perf_counter()-start, summaries=summaries, selection_score=selection,
        unsupported_ids=[c['id'] for c in cases if c['tokens'] > config['context_length']], results=results,
        limitations=manifest['design']['limitations']))
    print(summaries, flush=True)


if __name__ == '__main__':
    main()

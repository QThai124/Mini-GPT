"""Diagnostic control: give the old completion model its natural prompt format."""
import argparse
from pathlib import Path
import time

from evaluate.generation import GenerationConfig
from evaluate.instruction import lexical_scores
from inference.engine import InferenceEngine
from train.common import file_hash, read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=Path('artifacts/models/gpt-quality-v3'))
    p.add_argument('--manifest', type=Path, default=Path('outputs/instruction-v4-balanced/manifest.json'))
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--selection-lock', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    engine = InferenceEngine(a.bundle, device='cpu')
    manifest = read_json(a.manifest)
    if a.split == 'test':
        if not a.selection_lock:raise ValueError('Test requires locked checkpoint selection')
        lock = read_json(a.selection_lock)
        if engine.info['checkpoint_sha256'] not in lock['test_checkpoint_sha256'] or file_hash(a.manifest) != lock['manifest_sha256']:
            raise ValueError('Test provenance not locked')
    suite = manifest['evaluation'][a.split + '_known']
    if file_hash(suite['file']) != suite['sha256']:raise ValueError('Suite changed')
    config = GenerationConfig(max_new_tokens=112, greedy=True, valid_utf8=True, context_length=256)
    start = time.perf_counter(); rows = []
    for i, item in enumerate(read_json(suite['file'])):
        prompt = item['title'] + ' là'
        result = engine.complete(prompt, config)
        prediction = result['text'].strip()
        rows.append({**item, 'natural_prompt': prompt, 'prediction': prediction,
                     'scores': lexical_scores(prediction, item['response']), 'stop': result['stop']})
        if (i + 1) % 16 == 0:print(i + 1, flush=True)
    summary = {key: sum(r['scores'][key] for r in rows) / len(rows)
               for key in ('exact_match', 'token_f1', 'word_trigram_repeat', 'replacement_characters')}
    write_json(a.output, {'purpose': 'Diagnostic natural-completion baseline; not used for selection',
        'split': a.split, 'checkpoint_sha256': engine.info['checkpoint_sha256'], 'manifest_sha256': file_hash(a.manifest),
        'examples': len(rows), 'summary': summary, 'seconds_cpu': time.perf_counter() - start, 'results': rows})
    print(summary)


if __name__ == '__main__':main()

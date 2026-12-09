"""Exercise a real local bundle on CPU without training or assigning quality labels.

Writes all samples, cache parity, cancellation, request validation and actual
attention reconstruction checks. These are software checks, not a quality gate.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import threading
import time

import torch

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from inference.results import save_result
from scripts.analysis.attention_map import analyse
from train.common import read_json, write_json


PROMPTS = ('Hà Nội là', 'Sông Hồng là con sông', 'Theo Sở Y tế Hà Nội,',
           'Sáng 2/12, tại TP HCM,', 'Ngày xửa ngày xưa, có hai anh em',
           'Hà Nội là ')


def run(bundle, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new output directory; previous evidence is preserved')
    engine = InferenceEngine(bundle, device='cpu')
    context = engine.manifest['batch_contract']['context_length']
    is_gpt = engine.info['model_config']['model_type'] == 'gpt'
    output.mkdir(parents=True)
    samples, cached_samples, parity = [], [], []
    for i, prompt in enumerate(PROMPTS, 1):
        config = GenerationConfig(max_new_tokens=48, greedy=True, valid_utf8=True,
                                  context_length=context,
                                  stop_at_sentence_end=True)
        timings, results = {}, []
        for cached in ((False, True) if is_gpt else (False,)):
            start = time.perf_counter()
            result = engine.complete(prompt, replace(config, use_kv_cache=cached))
            timings[str(cached)] = time.perf_counter() - start
            if not result['text'].startswith(result['normalized_prompt']) or '\ufffd' in result['text']:
                raise AssertionError('Prompt or UTF-8 preservation failed')
            result['id'] = f'local-{i:02d}'
            results.append(result)
        if is_gpt:
            equal = (results[0]['new_token_ids'] == results[1]['new_token_ids']
                     and results[0]['stop'] == results[1]['stop'])
            parity.append({'id': results[0]['id'], 'equal': equal, 'seconds': timings})
            cached_samples.append(results[1])
        samples.append(results[0])
    write_json(output / 'samples.json', samples)
    if is_gpt:
        write_json(output / 'samples-with-cache.json', cached_samples)
    if not all(p['equal'] for p in parity):
        raise AssertionError('CPU greedy cache parity failed; inspect saved samples')
    event = threading.Event(); event.set()
    cancelled = engine.complete(PROMPTS[0], cancel_event=event)
    if cancelled['stop'] != 'cancelled' or cancelled['new_token_ids']:
        raise AssertionError('Cancellation did not stop before generation')
    rejected = []
    for invalid_prompt in (None, 'a' * 8001):
        try:
            engine.complete(invalid_prompt)
        except ValueError:
            rejected.append(True)
        else:
            raise AssertionError('Invalid prompt was accepted')
    boundary = engine.complete('Hà Nội là ', GenerationConfig(
        max_new_tokens=24, greedy=True, valid_utf8=True, heal_trailing_space=True,
        context_length=context, use_kv_cache=engine.use_kv_cache))
    saved_boundary = save_result(boundary, folder=output / 'saved-results')
    if read_json(saved_boundary) != boundary:
        raise AssertionError('Saved result differs from the generated result')
    long_prompt = 'Hà Nội là thủ đô. ' * 90
    truncated = engine.complete(long_prompt, GenerationConfig(
        max_new_tokens=4, greedy=True, valid_utf8=True,
        context_length=context, use_kv_cache=engine.use_kv_cache))
    if not truncated['context_truncated']:
        raise AssertionError('Long-prompt context truncation was not reported')
    save_result(truncated, folder=output / 'saved-results')
    # No reviewer scores: this checks the mechanism on fresh local outputs,
    # not reproduction of the separately reviewed 56-example experiment.
    attention = None
    if is_gpt:
        usable = [s for s in samples if s['new_token_ids']]
        rows, _, difference = analyse(engine, usable, {})
        attention = {'samples': len(rows), 'max_recompute_difference': difference,
                     'per_sample': rows, 'quality_labels': None}
        write_json(output / 'attention-check.json', attention)
    summary = {'passed': True, 'device': 'cpu', 'torch': torch.__version__,
               'parameters': engine.info['parameters'],
               'checkpoint_sha256': engine.info['checkpoint_sha256'],
               'weights_sha256': engine.info['files']['model.pt'],
               'greedy_cache_parity': parity, 'cache_applicable': is_gpt,
               'generation_samples': len(samples), 'cancellation_passed': True,
               'invalid_prompts_rejected': len(rejected), 'context_truncation_reported': True,
               'attention_recompute_difference': attention['max_recompute_difference'] if attention else None,
               'scope': 'Local CPU software checks only; no training, quality claim or CUDA acceptance.'}
    write_json(output / 'verification.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.bundle, args.output)
    print(f"Passed: {result['parameters']:,} parameters, {len(result['greedy_cache_parity'])} CPU cache comparisons")


if __name__ == '__main__':
    main()

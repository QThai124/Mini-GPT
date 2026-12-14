"""CPU diagnostics for saved continuation failures; no training or quality labels."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import platform
import time

import torch
import tokenizers

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, filter_logits, generate, repetition_logits
from evaluate.gpt_cache import GPTDecodeCache
from evaluate.utf8 import UTF8Constraint
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json


ATOL, RTOL = 3e-5, 2e-5


def comparison(left, right):
    return {
        'max_abs': float((left - right).abs().max()),
        'within_tolerance': bool(torch.allclose(left, right, atol=ATOL, rtol=RTOL)),
    }


def describe(logits, chosen, tokenizer):
    probabilities = torch.softmax(logits.float(), dim=-1)
    values, indices = probabilities.topk(5)
    return {
        'chosen_id': chosen,
        'chosen_probability': float(probabilities[chosen]),
        'chosen_rank': 1 + int((logits > logits[chosen]).sum()),
        'entropy_nats': float(-(probabilities * probabilities.clamp_min(1e-30).log()).sum()),
        'top5': [
            {
                'id': int(i),
                'piece': tokenizer.id_to_token(int(i)),
                'decoded_alone': tokenizer.decode([int(i)]),
                'probability': float(v),
            }
            for v, i in zip(values, indices)
        ],
    }


def js_divergence(left, right):
    p, q = left.softmax(-1), right.softmax(-1)
    m = (p + q) / 2

    def kl(a):
        return (a * (a.clamp_min(1e-30).log() - m.clamp_min(1e-30).log())).sum()

    return float((kl(p) + kl(q)) / 2)


def onset_token(tokenizer, prompt_ids, generated, start):
    """Map a character span start to the first token whose decoded prefix covers it."""
    prefix = tokenizer.decode(prompt_ids)
    for i in range(len(generated)):
        text = tokenizer.decode(prompt_ids + generated[: i + 1])
        if text.startswith(prefix) and len(text) - len(prefix) > start:
            return i
    raise ValueError('Evidence span does not map to saved token IDs')


def processed_logits(raw, prompt_ids, generated_prefix, config, special, tokenizer):
    values = repetition_logits(raw, prompt_ids + generated_prefix, config)
    values[special['<bos>']] = values[special['<pad>']] = -torch.inf
    if config.valid_utf8:
        constraint = UTF8Constraint(tokenizer)
        for token in generated_prefix:
            constraint.accept(token)
        allowed = torch.tensor(constraint.allowed(remaining_tokens=config.max_new_tokens - len(generated_prefix)))
        values.masked_fill_(~allowed, -torch.inf)
        if not constraint.complete:
            values[special['<eos>']] = -torch.inf
    return filter_logits(values, config)


@torch.no_grad()
def diagnose(package, output):
    package, output = Path(package), Path(output)
    if output.exists():
        raise FileExistsError(output)
    root = Path(__file__).resolve().parents[2]
    preparation = package / 'outputs/member-c-preparation-20261201'
    sample_path = preparation / 'development-regression-samples.json'
    error_path = preparation / 'error-analysis-v2.json'
    samples, errors = read_json(sample_path), read_json(error_path)
    export = read_json(package / 'checkpoint/export-receipt.json')
    checkpoint = package / 'checkpoint/parent-6x512.pt'
    assert file_hash(checkpoint) == export['export_sha256']
    assert file_hash(sample_path) == errors['source_samples_sha256']
    by_id = {row['id']: row for row in errors['rows']}
    assert len(samples) == len(by_id) == 28
    assert {row['id'] for row in samples} == set(by_id)
    saved = load_checkpoint(checkpoint)
    manifest_path = package / 'source' / saved['provenance']['manifest_path']
    assert file_hash(manifest_path) == export['manifest_sha256']
    manifest = read_json(manifest_path)
    tokenizer_path = package / 'source' / manifest['tokenizer']['file']
    tokenizer = load_text_tokenizer(tokenizer_path, expected_sha256=export['tokenizer_sha256'])
    assert saved['provenance']['tokenizer_sha256'] == export['tokenizer_sha256']
    special = manifest['tokenizer']['special_token_ids']
    torch.set_num_threads(2)
    torch.manual_seed(42)
    models = {}
    for backend in ('manual', 'sdpa'):
        model = create_model({**saved['model_config'], 'attention_backend': backend}).eval()
        model.load_state_dict(saved['model'], strict=True)
        models[backend] = model
    output.mkdir(parents=True)
    cases = []
    started = time.perf_counter()
    for sample in samples:
        ident, prompt, historical = sample['id'], sample['prompt'], sample['new_token_ids']
        error = by_id[ident]
        assert hashlib.sha256(sample['text'].encode()).hexdigest() == error['source_text_sha256']
        assert sample['prompt'] == error['prompt'] and sample['continuation'] == error['continuation']
        a, b = error['evidence_span']
        assert sample['continuation'][a:b] == error['evidence_excerpt']
        config = GenerationConfig(**sample['config'])
        assert config.heal_trailing_space is False and config.use_kv_cache is False
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        assert tokenizer.decode(prompt_ids + historical) == sample['text']
        sequence = [special['<bos>'], *prompt_ids, *historical]
        # All received cases fit in the model context; no silent sliding approximation.
        assert len(sequence) <= config.context_length
        prefix_len = len(prompt_ids) + 1
        x = torch.tensor([sequence], dtype=torch.long)
        fixed = {backend: model(x)[0, prefix_len - 1 : len(sequence) - 1].float() for backend, model in models.items()}
        cache_logits = {}
        for backend, model in models.items():
            cache = GPTDecodeCache(model, config.context_length)
            values = [cache.forward(x[:, :prefix_len])[0]]
            for token in historical[:-1]:
                values.append(cache.forward(torch.tensor([[token]], dtype=torch.long))[0])
            cache_logits[backend] = torch.stack(values)
        numerical = {
            'manual_vs_sdpa_fixed_history': comparison(fixed['manual'], fixed['sdpa']),
            'manual_cache_vs_full_fixed_history': comparison(fixed['manual'], cache_logits['manual']),
            'sdpa_cache_vs_full_fixed_history': comparison(fixed['sdpa'], cache_logits['sdpa']),
        }
        onset = onset_token(tokenizer, prompt_ids, historical, a)
        probes = []
        for step in sorted({0, onset}):
            past = sequence[: prefix_len + step]
            raw = models['manual'](torch.tensor([past]))[0, -1].float()
            numerical[f'causal_prefix_step_{step}'] = comparison(raw, fixed['manual'][step])
            processed = processed_logits(raw, prompt_ids, historical[:step], config, special, tokenizer)
            unpenalized = processed_logits(
                raw, prompt_ids, historical[:step], replace(config, repetition_penalty=1.0), special, tokenizer
            )
            probes.append(
                {
                    'step_zero_based': step,
                    'saved_prefix': tokenizer.decode(prompt_ids + historical[:step]),
                    'historical_next_piece': tokenizer.id_to_token(historical[step]),
                    'raw': describe(raw, historical[step], tokenizer),
                    'locked_decoder': describe(processed, historical[step], tokenizer),
                    'without_repetition_penalty_distribution_only': describe(unpenalized, historical[step], tokenizer),
                    'prompt_token_penalized_ids': sorted(set(prompt_ids) & set(torch.topk(raw, 5).indices.tolist())),
                }
            )
        outputs = {}
        for backend, model in models.items():
            for cached in (False, True):
                key = backend + ('_cached' if cached else '_full')
                outputs[key] = generate(
                    model, tokenizer, prompt, replace(config, use_kv_cache=cached), special_ids=special, device='cpu'
                )
        baseline = outputs['manual_full']
        generated = baseline['new_token_ids']
        common = 0
        for left, right in zip(historical, generated):
            if left != right:
                break
            common += 1
        # Teacher forcing follows C's saved output, not a correct human continuation.
        free_comparison = []
        for step in sorted({0, min(onset, len(generated))}):
            old_raw = fixed['manual'][step]
            free_prefix = [special['<bos>'], *prompt_ids, *generated[:step]]
            free_raw = models['manual'](torch.tensor([free_prefix]))[0, -1].float()
            free_comparison.append(
                {
                    'step_zero_based': step,
                    'prefixes_equal': historical[:step] == generated[:step],
                    'js_divergence_nats': js_divergence(old_raw, free_raw),
                    'saved_history_prefix': tokenizer.decode(prompt_ids + historical[:step]),
                    'free_running_prefix': tokenizer.decode(prompt_ids + generated[:step]),
                    'historical_token_under_saved_prefix': describe(old_raw, historical[step], tokenizer),
                    'historical_token_under_free_prefix': describe(free_raw, historical[step], tokenizer),
                }
            )
        result = {
            'id': ident,
            'prompt': prompt,
            'generation_config': asdict(config),
            'historical_failure': {
                'primary': error['primary_failure'],
                'tags': error['secondary_tags'],
                'onset_bucket': error['onset_bucket'],
                'evidence_span_characters': [a, b],
                'evidence_excerpt': error['evidence_excerpt'],
                'diagnostic_note': error['diagnostic_note'],
                'label_source': 'C error-analysis-v2; not new independent human grading',
            },
            'historical_sample': sample,
            'historical_onset_token_zero_based': onset,
            'fixed_history_numerical_checks': numerical,
            'distribution_probes': probes,
            'teacher_forced_saved_vs_free_prefix': free_comparison,
            'gold_continuation_available': False,
            'cpu_outputs': outputs,
            'cpu_modes_match': {
                key: row['new_token_ids'] == generated and row['stop'] == baseline['stop']
                for key, row in outputs.items()
            },
            'cpu_matches_historical_cuda_tokens': generated == historical,
            'common_prefix_tokens_with_historical': common,
            'all_numerical_checks_passed': all(row['within_tolerance'] for row in numerical.values()),
        }
        write_json(output / (ident + '.json'), result)
        cases.append(result)
        print(
            f'{ident}: numerical={result["all_numerical_checks_passed"]}; '
            f'CPU modes={all(result["cpu_modes_match"].values())}; '
            f'historical exact={result["cpu_matches_historical_cuda_tokens"]}',
            flush=True,
        )
    assert all(
        torch.equal(value, saved['model'][name])
        for model in models.values()
        for name, value in model.state_dict().items()
    )
    summary = {
        'cases': len(cases),
        'numerical_passes': sum(c['all_numerical_checks_passed'] for c in cases),
        'cpu_generation_mode_matches': sum(all(c['cpu_modes_match'].values()) for c in cases),
        'historical_cuda_exact_token_matches': sum(c['cpu_matches_historical_cuda_tokens'] for c in cases),
        'max_abs_by_check': {
            name: max(c['fixed_history_numerical_checks'][name]['max_abs'] for c in cases)
            for name in (
                'manual_vs_sdpa_fixed_history',
                'manual_cache_vs_full_fixed_history',
                'sdpa_cache_vs_full_fixed_history',
            )
        },
        'historical_failure_counts': dict(Counter(c['historical_failure']['primary'] for c in cases)),
        'checkpoint_sha256': file_hash(checkpoint),
        'tokenizer_sha256': file_hash(tokenizer_path),
        'samples_sha256': file_hash(sample_path),
        'error_analysis_sha256': file_hash(error_path),
        'source_hashes': {
            name: file_hash(root / name)
            for name in (
                'models/gpt.py',
                'evaluate/generation.py',
                'evaluate/gpt_cache.py',
                'scripts/analysis/diagnose_continuation.py',
            )
        },
        'runtime': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'tokenizers': tokenizers.__version__,
            'device': 'cpu',
            'precision': 'fp32',
            'threads': 2,
        },
        'tolerance': {'atol': ATOL, 'rtol': RTOL},
        'elapsed_seconds': time.perf_counter() - started,
        'weights_unchanged': True,
        'training_started': False,
        'new_quality_scores': False,
        'limitations': [
            'Historical output was sampled on CUDA; CPU is not exact CUDA replay.',
            'Teacher forcing uses saved model output, not a correct reference continuation.',
            'Distribution-only penalty probe does not change generation config or quality gates.',
            'Numerical agreement does not establish semantic quality or a data root cause.',
        ],
    }
    write_json(output / 'summary.json', summary)
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.package, args.output)

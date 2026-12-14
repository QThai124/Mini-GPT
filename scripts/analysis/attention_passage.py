"""Attention on the source passage when gpt-wiki-v4 writes with a Wikipedia opening.

The app puts the opening of the subject's Wikipedia article before the prompt:
``[<bos>, passage + paragraph break, prompt, continuation]``. This script takes
saved app-setting outputs, rebuilds that exact sequence by running the grounded
generation again (the new tokens, context length and article must match the
record), and passes it once through the model with the attention hooks of
``scripts.analysis.attention_map``, which check the recomputed weights against each
attention output.

For queries that predict continuation tokens, each layer reports the share of
attention on ``<bos>``, the passage, the prompt and earlier continuation tokens,
averaged over heads. The passage lift divides the passage share (outside
``<bos>``) by the share uniform attention over the visible keys would give it.
Outputs are grouped by the evaluator's saved ``unsupported_detail`` label: a
number, superlative or "một trong những" frame that the passage does not have.
The rules were fixed before any map was computed; the statistics describe where
attention goes, not why a detail is wrong.
"""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import random

import torch

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from inference.grounding import Grounding
from scripts.analysis.attention_map import capture_attention, spearman, token_labels
from train.common import file_hash, read_json, write_json

REGIONS = ('bos', 'passage', 'prompt', 'continuation')
KEYS = ('bos', 'passage', 'prompt', 'continuation', 'passage_excluding_bos', 'passage_lift', 'prompt_lift', 'entropy')


def region_shares(weights, passage_tokens, prompt_tokens):
    """Mean share per region, lifts and entropy over continuation queries.

    Layout: ``[<bos>, passage (passage_tokens), prompt (prompt_tokens), continuation]``.
    The query at ``i`` predicts token ``i + 1``, so continuation is predicted from
    the last prompt token onward.
    """
    heads, steps, _ = weights.shape
    start = passage_tokens + 1          # first prompt position
    first = start + prompt_tokens - 1   # last prompt position
    if passage_tokens < 1 or prompt_tokens < 1 or first >= steps - 1:
        raise ValueError('Need a passage, a prompt and at least one continuation token')
    rows = weights[:, first:steps - 1, :]
    bos = rows[..., 0]
    passage = rows[..., 1:start].sum(-1)
    prompt = rows[..., start:first + 1].sum(-1)
    continuation = rows[..., first + 1:].sum(-1)
    entropy = -(rows.clamp_min(1e-12).log() * rows).sum(-1)
    outside = (1 - bos).clamp_min(1e-12)
    visible = torch.arange(first, steps - 1, dtype=weights.dtype)  # non-<bos> keys seen by query i
    return {'bos': bos.mean().item(), 'passage': passage.mean().item(), 'prompt': prompt.mean().item(),
            'continuation': continuation.mean().item(),
            'passage_excluding_bos': (passage / outside).mean().item(),
            'passage_lift': ((passage / outside) / (passage_tokens / visible)).mean().item(),
            'prompt_lift': ((prompt / outside) / (prompt_tokens / visible)).mean().item(),
            'entropy': entropy.mean().item()}


def bootstrap_difference(a, b, *, draws=10000, seed=0):
    """mean(a) - mean(b) and its 95% percentile interval, resampling each group."""
    rng = random.Random(seed)
    mean = lambda values: sum(values) / len(values)
    samples = sorted(mean(rng.choices(a, k=len(a))) - mean(rng.choices(b, k=len(b))) for _ in range(draws))
    return {'difference': mean(a) - mean(b), 'low': samples[int(0.025 * draws)],
            'high': samples[int(0.975 * draws) - 1]}


def load_samples(paths, profile='base'):
    """App-setting outputs that read a passage, with the file each came from."""
    samples = []
    for path in paths:
        record = read_json(path)
        config = record['profiles'][profile]
        for output in record['outputs']:
            if output['profile'] == profile and output['source_article']:
                samples.append({'file': path, 'record': record, 'config': config, 'output': output})
    return samples


def rebuild(engine, grounding, sample):
    """The token sequence the model read and wrote, checked against the saved output."""
    names = {field.name for field in fields(GenerationConfig)}
    config = GenerationConfig(**{key: value for key, value in sample['config'].items() if key in names})
    saved = sample['output']
    result = grounding.complete(engine, saved['prompt'], config)
    source = result['grounding']['source'] or {}
    if (result['new_token_ids'] != saved['new_token_ids'] or result.get('context_tokens') != saved['context_tokens']
            or source.get('article_id') != saved['source']['article_id']):
        raise ValueError(f"{saved['id']}: the rerun does not reproduce the saved output")
    bos = engine.manifest['tokenizer']['special_token_ids']['<bos>']
    context_ids = engine.tokenizer.encode(result['context'], add_special_tokens=False).ids
    model_prompt = result.get('prompt_boundary', {}).get('model_prompt', saved['prompt'])
    prompt_ids = engine.tokenizer.encode(model_prompt, add_special_tokens=False).ids
    sequence = [bos, *context_ids, *prompt_ids, *saved['new_token_ids']]
    if len(sequence) > engine.model.config.context_length:
        raise ValueError(f"{saved['id']} exceeds the context window")
    return sequence, len(context_ids), len(prompt_ids)


def analyse(engine, grounding, samples):
    rows, maps, worst = [], {}, 0.0
    for sample in samples:
        saved = sample['output']
        key = f"{Path(sample['file']).stem}/{saved['id']}"
        sequence, passage_tokens, prompt_tokens = rebuild(engine, grounding, sample)
        weights, difference = capture_attention(engine.model, torch.tensor([sequence]))
        worst = max(worst, difference)
        rows.append({'key': key, 'file': Path(sample['file']).name, 'id': saved['id'],
                     'unsupported_detail': saved['unsupported_detail'], 'passage_tokens': passage_tokens,
                     'prompt_tokens': prompt_tokens, 'continuation_tokens': len(saved['new_token_ids']),
                     'layers': [region_shares(w, passage_tokens, prompt_tokens) for w in weights]})
        maps[key] = (sequence, passage_tokens, prompt_tokens, weights)
    return rows, maps, worst


def summarise(rows, n_layer):
    groups = {'supported': [r for r in rows if not r['unsupported_detail']],
              'unsupported': [r for r in rows if r['unsupported_detail']]}
    summary = {'samples': len(rows), **{name: len(group) for name, group in groups.items()}, 'layers': []}
    for layer in range(n_layer):
        entry = {'layer': layer + 1}
        for key in KEYS:
            values = {name: [r['layers'][layer][key] for r in group] for name, group in groups.items()}
            everything = [r['layers'][layer][key] for r in rows]
            entry[key] = {'all': sum(everything) / len(everything),
                          **{name: sum(v) / len(v) for name, v in values.items()},
                          'spearman_with_passage_tokens': spearman(everything, [r['passage_tokens'] for r in rows])}
        lift = {name: [r['layers'][layer]['passage_lift'] for r in group] for name, group in groups.items()}
        entry['passage_lift']['unsupported_minus_supported'] = bootstrap_difference(lift['unsupported'],
                                                                                    lift['supported'])
        summary['layers'].append(entry)
    summary['layers_with_interval_excluding_zero'] = [
        e['layer'] for e in summary['layers']
        if e['passage_lift']['unsupported_minus_supported']['low'] > 0
        or e['passage_lift']['unsupported_minus_supported']['high'] < 0]
    return summary


def pick_cases(rows, file_name):
    """First output by id in ``file_name`` without and with an unsupported detail."""
    chosen = sorted((r for r in rows if r['file'] == file_name), key=lambda r: r['id'])
    return (next(r['key'] for r in chosen if not r['unsupported_detail']),
            next(r['key'] for r in chosen if r['unsupported_detail']))


def plot(path, maps, cases, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={'width_ratios': [1, 1, 1.05]})
    titles = ('Không có chi tiết ngoài đoạn', 'Có chi tiết ngoài đoạn')
    for ax, title, case in zip(axes[:2], titles, cases):
        sequence, passage_tokens, prompt_tokens, weights = maps[case]
        first = passage_tokens + prompt_tokens
        mean = torch.stack(weights).mean(dim=(0, 1))[first:-1].numpy()
        ax.imshow(mean, aspect='auto', cmap='magma', vmin=0, vmax=0.3, interpolation='nearest')
        ax.axvline(0.5, color='white', lw=0.6)
        ax.axvline(passage_tokens + 0.5, color='cyan', lw=0.8)
        ax.axvline(first + 0.5, color='lime', lw=0.8)
        ax.set_title(f"{title}\n{case.split('/')[-1]}", fontsize=7.5)
        ax.set_xlabel('Vị trí được nhìn (key)')
        ax.set_ylabel('Token sinh (query)')
    ax = axes[2]
    layers = [e['layer'] for e in summary['layers']]
    for group, color, label in (('supported', 'tab:green', 'Không có chi tiết ngoài đoạn'),
                                ('unsupported', 'tab:red', 'Có chi tiết ngoài đoạn')):
        ax.plot(layers, [e['passage_lift'][group] for e in summary['layers']], '-', color=color, marker='o',
                ms=2.5, label=f"{label} ({summary[group]})")
    ax.axhline(1, color='grey', lw=0.6, ls=':')
    ax.set_xlabel('Lớp'); ax.set_ylabel('Lift của đoạn nguồn (1 = chia đều)'); ax.set_xticks(layers)
    ax.set_ylim(bottom=0); ax.legend(fontsize=6, loc='upper right', frameon=False)
    ax.set_title(f"Trung bình {summary['samples']} câu sinh", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--bundle', type=Path, default=Path('artifacts/models/gpt-wiki-v4'))
    parser.add_argument('--reference', type=Path, default=Path('artifacts/knowledge/wiki-reference-v3-alias'))
    parser.add_argument('--samples', type=Path, nargs='+', required=True)
    parser.add_argument('--case-file', required=True, help='File name whose outputs give the two figure cases')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'{args.output} exists')

    engine = InferenceEngine(args.bundle, use_kv_cache=False)
    grounding = Grounding(args.reference)
    samples = load_samples(args.samples)
    for sample in samples:
        record = sample['record']
        if record['weights_sha256'] != engine.info['files']['model.pt'] \
                or record['grounding']['index_sha256'] != grounding.info['index_sha256']:
            raise ValueError(f"{sample['file']} was written with other weights or another reference index")
    rows, maps, worst = analyse(engine, grounding, samples)
    summary = summarise(rows, engine.model.config.n_layer)
    cases = pick_cases(rows, args.case_file)
    args.output.mkdir(parents=True)
    figure = args.output / 'attention-passage.png'
    plot(figure, maps, cases, summary)
    write_json(args.output / 'attention-summary.json', {
        'schema': 'attention-passage-v1',
        'rules': {'label': 'saved unsupported_detail of the evaluator', 'samples': 'base profile, passage read',
                  'queries': 'positions predicting continuation tokens; mean over heads',
                  'interval': '95% percentile bootstrap, each group resampled, 10000 draws, seed 0',
                  'cases': f'first id in {args.case_file} without and with an unsupported detail'},
        'bundle': args.bundle.as_posix(), 'weights_sha256': engine.info['files']['model.pt'],
        'reference_index_sha256': grounding.info['index_sha256'],
        'samples': {Path(p).as_posix(): file_hash(p) for p in args.samples},
        'max_recompute_difference': worst, 'cases': {'supported': cases[0], 'unsupported': cases[1]},
        'case_tokens': {case: token_labels(engine.tokenizer, maps[case][0]) for case in cases},
        'summary': summary, 'per_sample': rows})
    print(json.dumps({'figure': str(figure), 'samples': summary['samples'], 'supported': summary['supported'],
                      'unsupported': summary['unsupported'], 'max_recompute_difference': worst,
                      'layers_differing': summary['layers_with_interval_excluding_zero']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

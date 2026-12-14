"""Attention maps and attention-share statistics for saved continuations.

Each saved sample is re-encoded as ``[<bos>, prompt, continuation]`` and passed
once through the model. A forward hook on every attention module recomputes the
softmax weights from the module input and checks that ``weights @ V`` followed
by the output projection reproduces the module output, so the maps are the
weights the model actually used. No weights or model code are changed.

For query positions that predict continuation tokens, each layer reports the
attention share on ``<bos>``, on the prompt, on earlier continuation tokens and
the mean entropy, averaged over heads. Labels come from two blind reviews with
the locked 0-2 rubric. The rules below are fixed before any map is read:

* score = total of reviewer A + total of reviewer B (0-12); samples missing a
  complete score from either reviewer are excluded;
* passed = at least one reviewer passes the sample (rubric total >= 5, no 0);
* figure cases = highest and lowest score; ties go to the smallest sample id.

The statistics are correlational. They describe where attention goes, not why
an output is incoherent.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from evaluate.paired_review import score
from evaluate.utf8 import byte_level_tokens
from inference.engine import InferenceEngine
from train.common import file_hash, read_json, write_json

REGIONS = ('bos', 'prompt', 'continuation')


def capture_attention(model, input_ids, *, tolerance=1e-4):
    """Return per-layer weights ``[heads, T, T]`` for one sequence and the
    largest difference between recomputed and actual attention outputs."""
    records, handles = [], []

    def hook(module, inputs, output):
        x = inputs[0]
        batch, steps, channels = x.shape
        q, k, v = module.qkv(x).split(channels, dim=-1)
        shape = (batch, steps, module.n_head, module.head_dim)
        q, k, v = (t.view(*shape).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(module.head_dim)
        mask = torch.ones(steps, steps, dtype=torch.bool, device=x.device).tril()
        weights = torch.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(batch, steps, channels)
        difference = (module.proj(attended) - output).abs().max().item()
        records.append((weights[0].detach(), difference))

    for block in model.blocks:
        handles.append(block.attn.register_forward_hook(hook))
    try:
        if model.training:
            raise ValueError('Attention maps require eval mode (dropout off)')
        with torch.no_grad():
            model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    worst = max(d for _, d in records)
    if worst > tolerance:
        raise RuntimeError(f'Recomputed attention differs from the model by {worst:.3g}')
    return [w for w, _ in records], worst


def region_shares(weights, prompt_tokens):
    """Mean attention share per region and entropy for continuation queries.

    Sequence layout is ``[<bos>, prompt (prompt_tokens), continuation]``. The
    query at position ``i`` predicts token ``i + 1``, so queries from the last
    prompt token onward predict continuation tokens.
    """
    heads, steps, _ = weights.shape
    first = prompt_tokens  # index of the last prompt token
    if not 1 <= prompt_tokens < steps - 1:
        raise ValueError('Need at least one prompt token and one continuation token')
    rows = weights[:, first : steps - 1, :]
    bos = rows[..., 0]
    prompt = rows[..., 1 : prompt_tokens + 1].sum(-1)
    continuation = rows[..., prompt_tokens + 1 :].sum(-1)
    entropy = -(rows.clamp_min(1e-12).log() * rows).sum(-1)
    outside_bos = (1 - bos).clamp_min(1e-12)
    # Query i sees i non-<bos> keys. Uniform attention over them would give the
    # prompt a share of prompt_tokens / i; lift > 1 means the prompt gets more.
    visible = torch.arange(first, steps - 1, dtype=weights.dtype)
    lift = (prompt / outside_bos) / (prompt_tokens / visible)
    return {
        'bos': bos.mean().item(),
        'prompt': prompt.mean().item(),
        'continuation': continuation.mean().item(),
        'prompt_excluding_bos': (prompt / outside_bos).mean().item(),
        'prompt_lift': lift.mean().item(),
        'entropy': entropy.mean().item(),
    }


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for position in range(i, j + 1):
            result[order[position]] = (i + j) / 2 + 1
        i = j + 1
    return result


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else None


def review_labels(packet, mapping, reviews, arm):
    """Map original sample ids of one arm to the two reviewers' scores."""
    if len(reviews) != 2 or {r.get('reviewer_slot') for r in reviews} != {'A', 'B'}:
        raise ValueError('Exactly two review slots A and B are required')
    identities = [r.get('reviewer', '').strip().casefold() for r in reviews if isinstance(r.get('reviewer'), str)]
    if len(identities) != 2 or not all(identities) or identities[0] == identities[1]:
        raise ValueError('Two distinct reviewer identities are required; identities do not prove independence')
    arms = {row['sample_id']: (row['original_id'], row['arm']) for row in mapping}
    if len(arms) != len(mapping) or len(set(arms.values())) != len(mapping):
        raise ValueError('Duplicate sample or original arm in mapping')
    if arm not in {value[1] for value in arms.values()}:
        raise ValueError('Requested arm is absent from mapping')
    labels = {}
    for review in reviews:
        if review['packet_sha256'] != packet:
            raise ValueError('Review does not belong to this packet')
        slot = review['reviewer_slot']
        seen = set()
        for row in review['rows']:
            if row['sample_id'] in seen or row['sample_id'] not in arms:
                raise ValueError('Duplicate or foreign review row')
            seen.add(row['sample_id'])
            original, row_arm = arms[row['sample_id']]
            if row_arm == arm:
                labels.setdefault(original, {})[slot] = score(row['scores'])
    result = {}
    for original, slots in labels.items():
        if len(slots) == len(reviews) and all(s['complete'] for s in slots.values()):
            result[original] = {
                'score': sum(s['total'] for s in slots.values()),
                'passed': any(s['passed'] for s in slots.values()),
                'by_reviewer': {k: s['total'] for k, s in sorted(slots.items())},
            }
    return result


def validate_packet_samples(packet, mapping, samples, arm):
    """Prevent a valid review hash from labelling unrelated model outputs."""
    pairs = {row['pair_id']: row for row in packet['pairs']}
    if len(pairs) != len(packet['pairs']):
        raise ValueError('Duplicate pair in packet')
    expected = {ident + '-' + side for ident in pairs for side in ('X', 'Y')}
    if len(mapping) != len(expected) or {r['sample_id'] for r in mapping} != expected:
        raise ValueError('Mapping does not cover the packet exactly')
    by_id = {row['id']: row for row in samples}
    selected = [row for row in mapping if row['arm'] == arm]
    if (
        not samples
        or len(by_id) != len(samples)
        or len(selected) != len(samples)
        or {r['original_id'] for r in selected} != set(by_id)
    ):
        raise ValueError('Samples must cover the selected arm exactly, without duplicates')
    for row in selected:
        pair_id, side = row['sample_id'].rsplit('-', 1)
        sample, pair = by_id[row['original_id']], pairs[pair_id]
        if sample['prompt'] != pair['prompt'] or sample['continuation'] != pair[side]:
            raise ValueError(f"Saved sample {sample['id']} differs from reviewed packet")


def token_labels(tokenizer, ids):
    raw = byte_level_tokens(tokenizer)
    return [raw[i].decode('utf-8', 'replace') for i in ids]


def analyse(engine, samples, labels):
    bos = engine.manifest['tokenizer']['special_token_ids']['<bos>']
    rows, maps, worst = [], {}, 0.0
    for sample in samples:
        if sample['id'] in maps:
            raise ValueError('Duplicate sample id')
        # A single teacher-forced pass cannot reproduce sliding-window or
        # healed-prompt generation. Reject those inputs rather than drawing a
        # plausible map of a different sequence.
        core = sample['prompt'].rstrip(' ')
        healed = (
            sample.get('config', {}).get('heal_trailing_space')
            and core
            and not core[-1].isspace()
            and sample['prompt'].endswith(' ')
        )
        if sample.get('prompt_boundary') or healed:
            raise ValueError('Healed prompt samples require their original model sequence; unsupported here')
        for field, expected in (
            ('model_checkpoint_sha256', engine.info['checkpoint_sha256']),
            ('tokenizer_sha256', engine.info['files']['tokenizer.json']),
        ):
            if field in sample and sample[field] != expected:
                raise ValueError(f'Sample/bundle mismatch: {field}')
        prompt_ids = engine.tokenizer.encode(sample['prompt'], add_special_tokens=False).ids
        sequence = [bos, *prompt_ids, *sample['new_token_ids']]
        limit = min(
            engine.model.config.context_length,
            sample.get('config', {}).get('context_length', engine.model.config.context_length),
        )
        if len(sequence) > limit or sample.get('context_truncated'):
            raise ValueError(f"{sample['id']} exceeds the context window")
        decoded_prompt = engine.tokenizer.decode(prompt_ids)
        decoded_text = engine.tokenizer.decode(prompt_ids + sample['new_token_ids'])
        if not decoded_text.startswith(decoded_prompt) or decoded_text[len(decoded_prompt) :] != sample['continuation']:
            raise ValueError(f"{sample['id']} token IDs do not reproduce the reviewed continuation")
        weights, difference = capture_attention(engine.model, torch.tensor([sequence]))
        worst = max(worst, difference)
        layers = [region_shares(w, len(prompt_ids)) for w in weights]
        row = {
            'id': sample['id'],
            'prompt_tokens': len(prompt_ids),
            'continuation_tokens': len(sample['new_token_ids']),
            'layers': layers,
        }
        row.update(labels.get(sample['id'], {}))
        rows.append(row)
        maps[sample['id']] = (sequence, len(prompt_ids), weights)
    return rows, maps, worst


def summarise(rows, n_layer):
    scored = [r for r in rows if 'score' in r]
    if not scored:
        raise ValueError('No samples have complete scores from both reviewers')
    summary = {'samples': len(rows), 'scored': len(scored), 'passed': sum(r['passed'] for r in scored), 'layers': []}
    for layer in range(n_layer):
        entry = {'layer': layer + 1}
        for key in ('bos', 'prompt', 'prompt_excluding_bos', 'prompt_lift', 'continuation', 'entropy'):
            values = [r['layers'][layer][key] for r in scored]
            groups = {
                name: [r['layers'][layer][key] for r in scored if r['passed'] is flag]
                for name, flag in (('passed', True), ('failed', False))
            }
            entry[key] = {
                'all': sum(values) / len(values),
                **{name: (sum(v) / len(v) if v else None) for name, v in groups.items()},
                'spearman_with_score': spearman(values, [r['score'] for r in scored]),
                'spearman_with_prompt_tokens': spearman(values, [r['prompt_tokens'] for r in scored]),
            }
        summary['layers'].append(entry)
    return summary


def pick_cases(rows):
    scored = sorted((r for r in rows if 'score' in r), key=lambda r: r['id'])
    best = max(scored, key=lambda r: r['score'])  # max keeps the first (smallest id) on ties
    worst = min(scored, key=lambda r: r['score'])
    return best['id'], worst['id']


def plot(path, engine, maps, cases, summary, rows):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8})
    by_id = {r['id']: r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={'width_ratios': [1, 1, 1.05]})
    for ax, (title, case) in zip(axes[:2], (('Điểm cao nhất', cases[0]), ('Điểm thấp nhất', cases[1]))):
        sequence, prompt_tokens, weights = maps[case]
        mean = torch.stack(weights).mean(dim=(0, 1))[prompt_tokens:-1].numpy()
        ax.imshow(mean, aspect='auto', cmap='magma', vmin=0, vmax=0.3)
        ax.axvline(0.5, color='white', lw=0.6)
        ax.axvline(prompt_tokens + 0.5, color='cyan', lw=0.8)
        ax.set_title(f"{title}: {case} (điểm {by_id[case]['score']}/12)", fontsize=8)
        ax.set_xlabel('Vị trí được nhìn (key)')
        ax.set_ylabel('Token sinh (query)')
    ax = axes[2]
    layers = [e['layer'] for e in summary['layers']]
    for group, color in (('passed', 'tab:green'), ('failed', 'tab:red')):
        values = [e['prompt_lift'][group] for e in summary['layers']]
        ax.plot(layers, values, '-', color=color, marker='o', ms=2.5, label='Đạt' if group == 'passed' else 'Không đạt')
    ax.axhline(1, color='grey', lw=0.6, ls=':')
    ax.set_xlabel('Lớp')
    ax.set_ylabel('Lift của prompt (1 = chia đều)')
    ax.set_xticks(layers)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6, loc='lower right', frameon=False)
    ax.set_title(f"Trung bình {summary['scored']} mẫu ({summary['passed']} đạt)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--mapping', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, nargs='+', required=True)
    parser.add_argument('--arm', default='control', help='Arm in the mapping that holds --samples')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    engine = InferenceEngine(args.bundle, use_kv_cache=False)
    samples = read_json(args.samples)
    packet = file_hash(args.packet)
    reviews = [read_json(p) for p in args.reviews]
    mapping = read_json(args.mapping)
    validate_packet_samples(read_json(args.packet), mapping, samples, args.arm)
    labels = review_labels(packet, mapping, reviews, args.arm)
    rows, maps, worst = analyse(engine, samples, labels)
    summary = summarise(rows, engine.model.config.n_layer)
    cases = pick_cases(rows)
    tokens = {case: token_labels(engine.tokenizer, maps[case][0]) for case in cases}
    args.output.mkdir(parents=True, exist_ok=True)
    figure = args.output / 'attention-map.png'
    plot(figure, engine, maps, cases, summary, rows)
    write_json(
        args.output / 'attention-summary.json',
        {
            'schema': 'attention-map-v1',
            'rules': {
                'score': 'sum of reviewer totals (0-12)',
                'passed': 'either reviewer passes',
                'cases': 'highest and lowest score, ties to smallest id',
                'queries': 'positions predicting continuation tokens; mean over heads',
            },
            'bundle': str(args.bundle),
            'checkpoint_sha256': engine.info['checkpoint_sha256'],
            'samples': str(args.samples),
            'samples_sha256': file_hash(args.samples),
            'packet_sha256': packet,
            'reviews_sha256': [file_hash(p) for p in args.reviews],
            'mapping_sha256': file_hash(args.mapping),
            'reviewers': [{'slot': r['reviewer_slot'], 'identity': r['reviewer']} for r in reviews],
            'arm': args.arm,
            'max_recompute_difference': worst,
            'cases': {'highest': cases[0], 'lowest': cases[1]},
            'case_tokens': tokens,
            'summary': summary,
            'per_sample': rows,
        },
    )
    print(
        json.dumps(
            {
                'figure': str(figure),
                'cases': cases,
                'scored': summary['scored'],
                'passed': summary['passed'],
                'max_recompute_difference': worst,
            },
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()

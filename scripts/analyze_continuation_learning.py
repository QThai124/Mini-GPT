"""Audit existing continuation runs and reconstruct packed source exposure.

This is an offline diagnostic, not an evaluation or permission to extend training.
It never reads test/acceptance examples or changes existing experiment artifacts.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit_curve(rows, summary, config, interval=2000):
    """Use token-weighted train blocks, never a single noisy minibatch gap."""
    require(interval > 0, 'Invalid averaging interval')
    tokens = 0
    points = []
    for i, row in enumerate(rows, 1):
        require(row['step'] == i, 'Missing or reordered update')
        for name in ('train', 'validation'):
            if name not in row:
                continue
            metric = row[name]
            count, total, mean = (metric[k] for k in ('n_scored_tokens', 'sum_nll', 'mean_nll'))
            require(count > 0 and math.isfinite(mean) and mean >= 0, 'Invalid metric')
            require(math.isclose(total / count, mean, rel_tol=1e-10), 'Incorrect weighted NLL')
            require(math.isclose(math.exp(mean), metric['perplexity'], rel_tol=1e-10), 'Incorrect PPL')
        tokens += row['train']['n_scored_tokens']
        require(tokens == row['tokens_seen'], 'Incorrect cumulative targets')
        if 'validation' in row:
            block = rows[max(0, i - interval):i]
            count = sum(r['train']['n_scored_tokens'] for r in block)
            points.append(dict(step=i, tokens_seen=tokens, learning_rate=row['learning_rate'],
                               train_block_start=block[0]['step'], train_block_targets=count,
                               train_block_nll=sum(r['train']['sum_nll'] for r in block) / count,
                               validation_nll=row['validation']['mean_nll']))
    require(rows and points, 'Empty training or validation history')
    require(summary['status'] == 'completed', 'Run is not completed')
    require(len(rows) == summary['state']['step'] == config['total_steps'], 'Update count differs')
    require(tokens == summary['state']['tokens_seen'], 'Final target count differs')
    require(rows[-1]['validation'] == summary['last_validation'], 'Final validation differs')
    tail = next((p for p in points if p['step'] == len(rows) * 4 // 5), None)
    return dict(updates=len(rows), targets=tokens, points=points,
                final_validation_nll=points[-1]['validation_nll'],
                final_20pct_validation_improvement=(tail['validation_nll'] - points[-1]['validation_nll']) if tail else None,
                train_validation_gap_interpretable=False,
                gap_limitation='Training is changing weights with dropout on mixed packed sources; validation is eval-mode document-local news. These are not a matched train/validation gap.')


def window_visits(n_windows, state, seed):
    """Reproduce trainer.epoch_loader's CPU permutations without global RNG use."""
    epoch, offset = state['epoch'], state['sample_offset']
    require(n_windows > 0 and epoch >= 0 and 0 <= offset < n_windows, 'Invalid sampler state')
    visits = np.full(n_windows, epoch, dtype=np.int64)
    order = torch.randperm(n_windows, generator=torch.Generator().manual_seed(seed + epoch)).numpy()
    visits[order[:offset]] += 1
    return visits


def exposure_by_source(records, context_length, batch_size, state, seed):
    """Count source-owned content/EOS targets and boundary BOS targets separately.

    records: (source, group_id, targets_with_eos), in the frozen JSONL order.
    The packed target stream starts at absolute token 1, not token 0.
    """
    require(context_length > 0 and batch_size > 0, 'Invalid packing geometry')
    require(all(type(r[2]) is int and r[2] >= 1 for r in records), 'Invalid document length')
    encoded_length = sum(r[2] + 1 for r in records)
    n_windows = (encoded_length - 1) // context_length // batch_size * batch_size
    visits = window_visits(n_windows, state, seed)
    integral = np.concatenate(([0], np.cumsum(visits))) * context_length
    end = n_windows * context_length

    def cumulative(absolute_position):
        # Integral over scored absolute positions [1, absolute_position).
        p = min(max(absolute_position - 1, 0), end)
        block, within = divmod(p, context_length)
        return int(integral[block]) + (int(visits[block]) * within if within else 0)

    sources = defaultdict(lambda: dict(rows=0, document_targets=0, trained_document_targets=0,
                                      trained_bos_targets=0, groups=set(), exposed_groups=set()))
    position = 0
    for source, group, length in records:
        row = sources[source]
        exposure = cumulative(position + length + 1) - cumulative(position + 1)
        row['rows'] += 1
        row['document_targets'] += length
        row['trained_document_targets'] += exposure
        row['trained_bos_targets'] += cumulative(position + 1) - cumulative(position)
        row['groups'].add(group)
        if exposure:
            row['exposed_groups'].add(group)
        position += length + 1
    total = sum(r['trained_document_targets'] + r['trained_bos_targets'] for r in sources.values())
    require(total == state['tokens_seen'], 'Reconstructed exposure does not match logged targets')
    for row in sources.values():
        row['groups'] = len(row['groups'])
        row['exposed_groups'] = len(row['exposed_groups'])
        row['share_of_all_trained_targets'] = row['trained_document_targets'] / total
        row['document_target_exposures'] = row['trained_document_targets'] / row['document_targets']
    return dict(sources=dict(sources), packed_targets_per_epoch=end,
                trained_targets=total, packed_epoch_equivalents=total / end,
                dropped_tail_targets=encoded_length - 1 - end,
                sampler_torch_version=torch.__version__,
                reconstruction='Exact under frozen row lengths and trainer CPU randperm semantics; runtime compatibility recorded separately.')


def build(root, work, output):
    require(not output.exists(), 'Use a new output directory')
    manifest_path = root / 'outputs/continuation-news-augmentation-v2/augmented-manifest.json'
    manifest = read_json(manifest_path)
    record = manifest['split']['files']['train']
    corpus = root / record['file']
    require(sha256(corpus) == record['sha256'], 'Training corpus hash differs')
    lengths = []
    ids = set()
    with corpus.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            require(row['id'] not in ids and row.get('split', 'train') == 'train', 'Duplicate ID or non-training row')
            ids.add(row['id'])
            lengths.append((row['source'], row['group_id'], row['targets_with_eos']))
    require(len(lengths) == record['articles'], 'Article count differs')
    require(sum(r[2] for r in lengths) == record['expected_targets_with_eos'], 'Document targets differ')
    runs = {}
    evidence = {str(manifest_path.relative_to(root)): sha256(manifest_path),
                str(corpus.relative_to(root)): record['sha256']}
    reference_config = None
    for name in ('news-depth', 'learning-rate', 'tied'):
        folder = work / f'{name}-results/source/runs/fresh-candidate'
        config = read_json(folder / 'config.json')
        summary = read_json(folder / 'summary.json')
        environment = read_json(folder / 'environment.json')
        require(environment['torch'].split('+')[0] == torch.__version__.split('+')[0], 'CPU sampler PyTorch release differs')
        require(config['train']['grad_accumulation'] == 1, 'Unsupported accumulation for this diagnostic')
        require(config['provenance']['manifest_sha256'] == sha256(manifest_path), 'Manifest mismatch')
        require(config['provenance']['split_sha256']['train'] == record['sha256'], 'Train split mismatch')
        require(config['model']['context_length'] == manifest['batch_contract']['context_length'], 'Context mismatch')
        if reference_config is None:
            reference_config = config
        require(config['train']['seed'] == reference_config['train']['seed'], 'Sampler seeds differ')
        rows = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
        require(all(r['train']['n_scored_tokens'] == config['train']['batch_size'] * config['model']['context_length'] for r in rows), 'Non-full packed update')
        curves = audit_curve(rows, summary, config)
        exposure = exposure_by_source(lengths, config['model']['context_length'], config['train']['batch_size'],
                                      summary['state'], config['train']['seed'])
        runs[name] = dict(curve=curves, exposure=exposure, runtime=environment)
        for filename in ('metrics.jsonl', 'config.json', 'summary.json', 'environment.json'):
            path = folder / filename
            evidence[str(path.relative_to(root))] = sha256(path)
    prior_path = work / 'paired-context-diagnostic.json'
    prior = read_json(prior_path)
    prior_summary = {name: dict(checkpoint_sha256=model['checkpoint_sha256'],
                               groups={key: val['means'] for key, val in model['groups'].items()})
                     for name, model in prior['models'].items()}
    evidence[str(prior_path.relative_to(root))] = sha256(prior_path)
    result = dict(runs=runs, prior_context_probe=prior_summary, input_sha256=evidence,
                  limitations=['Source lengths reused from hash-locked audited corpus, not re-tokenized in this analysis.',
                               'Per-source exposure is reconstructed, not stored by the original trainer.',
                               'Prior context-probe checkpoints differ from current depth/LR/tied checkpoints.',
                               'Loss trends do not establish that more updates will improve free generation.',
                               'No new weights, test/acceptance generation, or promotion.'])
    output.mkdir(parents=True)
    (output / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# Continuation learning diagnostic', '',
             '| Run | Final news NLL | Improvement steps 16000–20000 | Packed epochs |',
             '|---|---:|---:|---:|']
    for name, run in runs.items():
        c, e = run['curve'], run['exposure']
        lines.append(f"| {name} | {c['final_validation_nll']:.6f} | {c['final_20pct_validation_improvement']:.6f} | {e['packed_epoch_equivalents']:.4f} |")
    lines += ['', 'The train/validation difference is not a matched generalization gap: source mixtures, dropout, packing and evaluation mode differ.', '',
              '| Source | Groups | Corpus targets | Reconstructed content/EOS exposures | Share of all targets |',
              '|---|---:|---:|---:|---:|']
    for source, r in runs['learning-rate']['exposure']['sources'].items():
        lines.append(f"| {source} | {r['groups']} | {r['document_targets']} | {r['trained_document_targets']} | {r['share_of_all_trained_targets']:.2%} |")
    lines += ['', 'Exposure excludes boundary BOS from source content/EOS counts; analysis.json accounts for both.',
              'The old paired-context probe already measures teacher top-1/top-5 and greedy reference agreement. Do not repeat it unchanged or interpret low exact agreement as semantic failure.',
              'Next: lock a source-balanced probe on the current untied LR6e-4 checkpoint, scoring true next-token ranks and reading fixed-prefix continuations. No training recipe is selected by this analysis alone.', '',
              'Limitations:'] + ['- ' + text for text in result['limitations']]
    (output / 'analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--work', type=Path, default=Path('runs/continuation-recovery-20261129'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = build(a.root.resolve(), (a.root / a.work).resolve(), a.output.resolve())
    print(json.dumps({n: r['curve']['final_validation_nll'] for n, r in result['runs'].items()}))


if __name__ == '__main__':
    main()

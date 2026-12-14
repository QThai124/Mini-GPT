"""Audit historical training logs, plot all seeds, and optionally export TensorBoard."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from scripts.analysis.reproduce_course_tables import reproduce


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_metrics(rows, summary, validation):
    require(len(rows) == 5630, 'Wrong number of updates')
    tokens = 0
    vals = []
    for step, row in enumerate(rows, 1):
        require(row['step'] == step, 'Missing, reordered or duplicate update')
        train = row['train']
        tokens += train['n_scored_tokens']
        require(row['tokens_seen'] == tokens, 'Cumulative training targets differ')
        for key in ('train', 'validation'):
            if key not in row:
                continue
            metric = row[key]
            require(metric['n_scored_tokens'] > 0, 'Empty metric')
            require(math.isfinite(metric['mean_nll']) and metric['mean_nll'] >= 0, 'Invalid loss')
            require(
                math.isclose(metric['sum_nll'] / metric['n_scored_tokens'], metric['mean_nll'], rel_tol=1e-12),
                'Weighted NLL differs',
            )
            require(math.isclose(math.exp(metric['mean_nll']), metric['perplexity'], rel_tol=1e-12), 'PPL differs')
        if 'validation' in row:
            require(row['validation']['n_scored_tokens'] == 119909, 'Validation coverage differs')
            vals.append(row)
    require(tokens == 21470230 == summary['state']['tokens_seen'], 'Final budget differs')
    require(rows[-1]['validation'] == summary['last_validation'], 'Final validation differs')
    best = min(vals, key=lambda r: r['validation']['mean_nll'])
    require(
        best['step'] == validation['step'] and best['validation']['mean_nll'] == validation['mean_nll'],
        'Selected checkpoint not best logged validation',
    )
    return dict(updates=len(rows), validation_points=len(vals), targets=tokens, best_step=best['step'])


def build(root, output, tensorboard=False, log_snapshot_dir=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Use a new evidence directory')
    # Provenance and all per-run evaluations must pass before producing the analysis.
    collected = []
    for name in ('lstm', 'gpt_small', 'gpt_medium', 'gpt_large'):
        for seed in (42, 43, 44):
            run = f'{name}-seed{seed}'
            folder = root / 'runs' / ('5090-v2' if seed == 42 else 'replications-v2') / run
            canonical = root / 'outputs/multiseed-5090' / run
            raw = (
                gzip.decompress((Path(log_snapshot_dir) / run / 'metrics.jsonl.gz').read_bytes())
                if log_snapshot_dir
                else (folder / 'metrics.jsonl').read_bytes()
            )
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            summary = json.loads((canonical / 'summary.json').read_text())
            val = json.loads((canonical / 'validation.json').read_text())
            cfg = json.loads(
                ((Path(log_snapshot_dir) / run if log_snapshot_dir else folder) / 'config.json').read_text()
            )
            reference = json.loads((canonical / 'config.json').read_text())
            require(cfg == reference, 'Historical and canonical configs differ: ' + run)
            receipt = audit_metrics(rows, summary, val)
            receipt.update(
                run=run,
                source=str((folder / 'metrics.jsonl').relative_to(root)).replace('\\', '/'),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
            collected.append((run, raw, rows, receipt))
    reproduce(root, output)
    aggregate = json.loads((output / 'aggregate.json').read_text())
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    gpts = [r for r in aggregate if r['model'] != 'LSTM']
    x = [r['parameters'] / 1e6 for r in gpts]
    fig, ax = plt.subplots(figsize=(8.4, 3.3), layout='constrained')
    for key, label, color, marker in [
        ('best_validation_nll', 'Best validation', '#008697', 'o'),
        ('final_validation_nll', 'Final validation', '#D67520', 's'),
    ]:
        ax.errorbar(
            x,
            [r[key + '_mean'] for r in gpts],
            yerr=[r[key + '_sd'] for r in gpts],
            label=label,
            color=color,
            marker=marker,
            capsize=4,
        )
    ax.set(xlabel='Parameters (million)', ylabel='Validation NLL', xticks=x)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output / 'scaling-three-seeds.png', dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.4, 3.3), layout='constrained')
    palette = {'lstm': '#777777', 'gpt_small': '#4BA3C3', 'gpt_medium': '#008697', 'gpt_large': '#D67520'}
    for name, label in [('lstm', 'LSTM'), ('gpt_small', 'GPT-S'), ('gpt_medium', 'GPT-M'), ('gpt_large', 'GPT-L')]:
        runs = [rows for run, _, rows, _ in collected if run.startswith(name + '-')]
        series = [[r for r in rows if 'validation' in r] for rows in runs]
        xs = [[r['step'] for r in rr] for rr in series]
        require(xs[0] == xs[1] == xs[2], 'Validation x-axis differs across seeds')
        means = [statistics.mean(series[s][i]['validation']['mean_nll'] for s in range(3)) for i in range(len(xs[0]))]
        sds = [statistics.stdev(series[s][i]['validation']['mean_nll'] for s in range(3)) for i in range(len(xs[0]))]
        xx = [t / 1000 for t in xs[0]]
        ax.plot(xx, means, label=label, color=palette[name])
        ax.fill_between(
            xx,
            [m - d for m, d in zip(means, sds)],
            [m + d for m, d in zip(means, sds)],
            alpha=0.13,
            color=palette[name],
        )
    ax.set(xlabel='Optimizer updates (thousand)', ylabel='Validation NLL')
    ax.legend(ncol=4)
    ax.grid(alpha=0.2)
    fig.savefig(output / 'validation-three-seeds.png', dpi=200)
    plt.close(fig)
    for run, raw, rows, receipt in collected:
        dest = output / 'historical-logs' / run
        dest.mkdir(parents=True)
        (dest / 'metrics.jsonl.gz').write_bytes(gzip.compress(raw, mtime=0))
        (dest / 'config.json').write_bytes((root / 'outputs/multiseed-5090' / run / 'config.json').read_bytes())
        if tensorboard:
            from tensorboard.compat.proto.event_pb2 import Event
            from tensorboard.compat.proto.summary_pb2 import Summary
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            writer = EventFileWriter(str(output / 'tensorboard' / run))
            now = time.time()
            for r in rows:
                values = [
                    Summary.Value(tag='train/nll', simple_value=r['train']['mean_nll']),
                    Summary.Value(tag='train/targets_seen', simple_value=r['tokens_seen']),
                    Summary.Value(tag='train/learning_rate', simple_value=r['learning_rate']),
                ]
                if 'validation' in r:
                    values.append(Summary.Value(tag='validation/nll', simple_value=r['validation']['mean_nll']))
                writer.add_event(Event(wall_time=now, step=r['step'], summary=Summary(value=values)))
            writer.close()
            reader = EventAccumulator(str(output / 'tensorboard' / run), size_guidance={'scalars': 0})
            reader.Reload()
            require(len(reader.Scalars('train/nll')) == 5630, 'TensorBoard roundtrip lost updates')
            require(
                reader.Scalars('train/targets_seen')[-1].value == 21470230, 'TensorBoard final target count differs'
            )
            require(
                math.isclose(
                    reader.Scalars('validation/nll')[-1].value, rows[-1]['validation']['mean_nll'], rel_tol=1e-6
                ),
                'TensorBoard validation differs',
            )
            receipt['tensorboard_roundtrip_verified'] = True
    (output / 'log-verification.json').write_text(
        json.dumps(
            dict(
                runs=[r for _, _, _, r in collected],
                total_updates=67560,
                tensorboard=tensorboard,
                scope='Retrospective conversion of original saved JSONL. Event wall time is export time, not original run time or evidence of historical sharing. No new training.',
            ),
            indent=2,
        ),
        encoding='utf-8',
    )
    print(json.dumps(dict(status='verified', runs=12, updates=67560, tensorboard=tensorboard)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tensorboard', action='store_true')
    p.add_argument('--log-snapshot-dir', type=Path)
    a = p.parse_args()
    build(a.root, a.output, a.tensorboard, a.log_snapshot_dir)

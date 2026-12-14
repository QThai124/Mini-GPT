"""Recompute course tables from frozen per-run evaluations, without training."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def reproduce(root, destination):
    root, destination = Path(root), Path(destination)
    if destination.exists():
        raise FileExistsError('Use a new output directory; existing evidence is preserved')
    sources, rows, signature = {}, [], None

    def read(relative):
        path = root / relative
        raw = path.read_bytes()
        sources[str(relative).replace('\\', '/')] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    labels = {'lstm': 'LSTM', 'gpt_small': 'GPT-S', 'gpt_medium': 'GPT-M', 'gpt_large': 'GPT-L'}
    for model, label in labels.items():
        for seed in (42, 43, 44):
            folder = Path('outputs/multiseed-5090') / f'{model}-seed{seed}'
            test, val, summary = [read(folder / f'{name}.json') for name in ('test', 'validation', 'summary')]
            current = {
                k: test[k]
                for k in (
                    'manifest_sha256',
                    'tokenizer_sha256',
                    'split_sha256',
                    'context_length',
                    'data_version',
                    'n_scored_tokens',
                )
            }
            if signature is None:
                signature = current
            require(current == signature, 'Mixed evaluation provenance')
            require(test['purpose'] == 'experiment' and test['split'] == 'test', 'Smoke or non-test record')
            require(test['seed'] == seed and test['n_scored_tokens'] == 123408, 'Wrong seed or target count')
            require(summary['status'] == 'completed' and summary['state']['step'] == 5630, 'Incomplete run')
            require(summary['state']['tokens_seen'] == 21470230, 'Unequal training budget')
            require(
                val['n_scored_tokens'] == 119909 and val['mean_nll'] == summary['state']['best_val_loss'],
                'Validation selection mismatch',
            )
            require(val['checkpoint_sha256'] == test['checkpoint_sha256'], 'Checkpoint selection mismatch')
            for key in (
                'manifest_sha256',
                'tokenizer_sha256',
                'split_sha256',
                'context_length',
                'data_version',
                'purpose',
                'source_sha256',
            ):
                require(
                    val[key] == test[key] == summary['provenance'][key],
                    f'Validation/training provenance differs: {key}',
                )
            require(val['split'] == 'val' and val['seed'] == seed, 'Wrong validation split or seed')
            require(
                val['model_config'] == test['model_config'] and val['parameters'] == test['parameters'],
                'Validation architecture differs',
            )
            require(
                val['step'] == test['step'] and 0 < val['step'] <= summary['state']['step'],
                'Invalid selected checkpoint step',
            )
            for record in (test, val, summary['last_validation']):
                require(
                    all(math.isfinite(record[k]) and record[k] >= 0 for k in ('sum_nll', 'mean_nll', 'perplexity')),
                    'Nonfinite or negative evaluation',
                )
                require(
                    record['n_scored_tokens'] > 0
                    and math.isclose(record['sum_nll'] / record['n_scored_tokens'], record['mean_nll'], rel_tol=1e-12),
                    'Invalid NLL',
                )
                require(math.isclose(math.exp(record['mean_nll']), record['perplexity'], rel_tol=1e-12), 'Invalid PPL')
            require(summary['last_validation']['n_scored_tokens'] == 119909, 'Wrong final validation target count')
            require(summary['last_validation']['mean_nll'] >= val['mean_nll'] - 1e-12, 'Best validation exceeds final')
            rows.append(
                dict(
                    model=label,
                    seed=seed,
                    parameters=test['parameters'],
                    nll=test['mean_nll'],
                    ppl=test['perplexity'],
                    seconds=summary['state']['elapsed_seconds'],
                    best_validation_nll=val['mean_nll'],
                    final_validation_nll=summary['last_validation']['mean_nll'],
                    selected_step=val['step'],
                    tokens_seen=summary['state']['tokens_seen'],
                )
            )
    bigram = read(Path('outputs/ngram-v2-grouped/test.json'))
    require({k: bigram[k] for k in signature} == signature, 'Bigram evaluation provenance differs')
    require(bigram['split'] == 'test' and bigram['order'] == 2, 'Wrong n-gram baseline')
    require(
        math.isclose(bigram['sum_nll'] / bigram['n_scored_tokens'], bigram['mean_nll'], rel_tol=1e-12),
        'Invalid bigram NLL',
    )
    require(math.isclose(math.exp(bigram['mean_nll']), bigram['perplexity'], rel_tol=1e-12), 'Invalid bigram PPL')
    original = read(Path('outputs/multiseed-5090/aggregate.json'))
    aggregate = []
    for label in labels.values():
        group = [r for r in rows if r['model'] == label]
        require(len({r['parameters'] for r in group}) == 1, 'Architecture changed across seeds')
        item = dict(model=label, parameters=group[0]['parameters'])
        for key in ('nll', 'ppl', 'seconds', 'best_validation_nll', 'final_validation_nll'):
            item[key + '_mean'] = statistics.mean(r[key] for r in group)
            item[key + '_sd'] = statistics.stdev(r[key] for r in group)
        expected = next(r for r in original if r['model'] == label)
        for key, old in (('nll', 'test_nll'), ('ppl', 'test_ppl'), ('seconds', 'trainer_seconds')):
            require(math.isclose(item[key + '_mean'], expected[old + '_mean'], rel_tol=1e-12), 'Published mean differs')
            require(
                math.isclose(item[key + '_sd'], expected[old + '_sample_sd'], rel_tol=1e-12), 'Published SD differs'
            )
        aggregate.append(item)
    destination.mkdir(parents=True)
    for name, content in (('runs', rows), ('aggregate', aggregate)):
        (destination / f'{name}.json').write_text(json.dumps(content, indent=2), encoding='utf-8')
        with (destination / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=content[0])
            writer.writeheader()
            writer.writerows(content)
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\begin{tabular}{lrrrr}',
        r'\toprule',
        r'Model & Tham số (triệu) & Test NLL & Test PPL & Trainer (phút)\\',
        r'\midrule',
    ]
    for r in aggregate:
        lines.append(
            f"{r['model']} & {r['parameters']/1e6:.2f} & {r['nll_mean']:.4f} $\\pm$ {r['nll_sd']:.4f} & {r['ppl_mean']:.3f} $\\pm$ {r['ppl_sd']:.3f} & {r['seconds_mean']/60:.2f} $\\pm$ {r['seconds_sd']/60:.2f}\\\\"
        )
    bigram_ppl = f"{bigram['perplexity']:.4f}".replace('.', ',')
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\caption{Mean $\pm$ SD mẫu trên ba seed. Mỗi run dùng cùng 21.470.230 target huấn luyện; test chấm đủ 123.408 target. Bigram cố định có PPL '
        + bigram_ppl
        + '.}',
        r'\label{tab:main}',
        r'\end{table*}',
    ]
    (destination / 'results-table.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    receipt = dict(
        status='verified',
        runs=len(rows),
        bigram_ppl=bigram['perplexity'],
        sources=sources,
        evaluation_signature=signature,
        scope='Recomputed tables from saved evaluations; no new training, inference, or checkpoint-file verification.',
    )
    (destination / 'verification.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = reproduce(args.root, args.output)
    print(json.dumps(dict(status=result['status'], runs=result['runs'], output=str(args.output))))

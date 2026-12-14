"""Run one fine-tuned arm of the lục bát experiment (GPT by default, or LSTM).

1. Fine-tune the starting model (``--init``) with seed 1201 at each learning
   rate in the grid (``--grid``; GPT default 3e-5, 1e-4, 3e-4).
2. Select the learning rate with the lowest validation NLL at the best
   checkpoint; a difference below 0.001 nat goes to the smaller rate.
3. Fine-tune again with seed 1202 at the selected rate.

Every run uses the base config with only ``learning_rate`` and ``seed``
replaced. A completed run is reused; an incomplete run directory stops the
script so it can be resumed or inspected by hand. The test split is not used.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

GRID = (3e-5, 1e-4, 3e-4)
SEEDS = (1201, 1202)
TIE = 0.001


def run_name(rate, seed):
    return f'lr{rate:g}-s{seed}'


def select_rate(results):
    """results: {rate: best validation NLL}. Smaller rate wins near-ties."""
    best = min(results.values())
    return min(rate for rate, loss in results.items() if loss - best < TIE)


def best_checkpoint(run_dir):
    state = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=True)['state']
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    final = summary['state']['step']
    return {
        'run': run_dir.name,
        'best_val_nll': state['best_val_loss'],
        'best_step': state['step'],
        'targets_at_best': state['tokens_seen'],
        'final_step': final,
        'best_is_final_step': state['step'] == final,
    }


def train(base, rate, seed, init, root):
    run_dir = root / run_name(rate, seed)
    summary = run_dir / 'summary.json'
    if summary.exists() and json.loads(summary.read_text(encoding='utf-8'))['status'] == 'completed':
        return run_dir
    if run_dir.exists():
        raise SystemExit(f'{run_dir} exists but is not completed; resume or inspect it first')
    config = json.loads(json.dumps(base))
    config['train'].update(learning_rate=rate, seed=seed)
    config_path = root / 'configs' / f'{run_name(rate, seed)}.json'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    subprocess.run(
        [
            sys.executable,
            '-X',
            'utf8',
            '-m',
            'scripts.training.train_quality',
            '--config',
            str(config_path),
            '--init',
            str(init),
            '--run-dir',
            str(run_dir),
        ],
        check=True,
    )
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/w2_gpt_kieu.json'))
    parser.add_argument('--init', type=Path, default=Path('artifacts/models/gpt-large-v2/model.pt'))
    parser.add_argument('--root', type=Path, default=Path('runs/w2-gpt-kieu'))
    parser.add_argument(
        '--grid',
        type=float,
        nargs=3,
        default=list(GRID),
        help='learning rates tried with seed 1201 (the LSTM arm used 3e-4 1e-3 3e-3)',
    )
    args = parser.parse_args()
    base = json.loads(args.config.read_text(encoding='utf-8'))
    args.root.mkdir(parents=True, exist_ok=True)
    grid = {rate: best_checkpoint(train(base, rate, SEEDS[0], args.init, args.root)) for rate in args.grid}
    rate = select_rate({r: g['best_val_nll'] for r, g in grid.items()})
    second = best_checkpoint(train(base, rate, SEEDS[1], args.init, args.root))
    record = {
        'grid': [dict(learning_rate=r, **g) for r, g in grid.items()],
        'tie_tolerance_nat': TIE,
        'selected_learning_rate': rate,
        'seed_runs': [grid[rate], second],
    }
    (args.root / 'selection.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()

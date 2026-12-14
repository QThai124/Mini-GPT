"""W2 LSTM weights-only warm start with the frozen target budget and LR grid.

Formal runs require CUDA BF16. --pilot permits a short CPU FP32 mechanism
check, whose provenance explicitly excludes it from experimental results.
"""

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from train.checkpoint import load_checkpoint
from train.common import (
    create_model,
    data_provenance,
    file_hash,
    read_json,
    seed_everything,
    source_provenance,
    write_json,
)
from train.trainer import TrainConfig, train_model

MANIFEST = Path('datasets/luc-bat-20261202/prepared/manifest.json')
BUNDLE = Path('artifacts/models/lstm-v2')
LR_GRID = (0.0003, 0.001, 0.003)
SEEDS = (1201, 1202)
WEIGHTS_SHA256 = 'c32b7e9219e1faa4dcad6c8b612b6560ce8835deab1f459a2532b406ec0a44dc'
LOCKS = {
    'docs/w2/W2_DESIGN.md': 'debfefd744b73ff43674478820fdd5480367f62d9b400c7dcb5bf62bd1337bbd',
    'evaluate/luc_bat.py': '23f058d766b5b60ece732ca8303cb2e89b9385aa0dc54c4442612d67435211d1',
}


def settings(lr, seed, *, pilot=False, device='cuda'):
    if lr not in LR_GRID or seed not in SEEDS:
        raise ValueError('Use the frozen LSTM LR grid and training seeds')
    if not pilot and device != 'cuda':
        raise ValueError('Formal W2 runs require CUDA BF16; CPU is pilot only')
    return TrainConfig(
        epochs=20,
        batch_size=16,
        grad_accumulation=1,
        learning_rate=lr,
        warmup_steps=41,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        clip_norm=1.0,
        seed=seed,
        device=device,
        precision='fp32' if pilot and device == 'cpu' else 'bf16',
        eval_every=41,
        checkpoint_every=41,
        max_steps=None,
        deterministic=True,
        allow_tf32=False,
        cudnn_enabled=False,
        dynamic_padding=True,
        loss_reduction='token_mean',
    )


def initialize(bundle=BUNDLE):
    """Verify original v2 weights before constructing a fresh optimizer."""
    descriptor = read_json(bundle / 'bundle.json')
    for name, digest in descriptor['files'].items():
        if file_hash(bundle / name) != digest:
            raise ValueError(f'Bundle checksum differs: {name}')
    if file_hash(bundle / 'model.pt') != WEIGHTS_SHA256:
        raise ValueError('W2 requires the frozen LSTM-v2 starting weights')
    saved = load_checkpoint(bundle / 'model.pt')
    cfg = saved['model_config']
    if cfg['model_type'] != 'lstm' or cfg['dropout'] != 0.1:
        raise ValueError('W2 requires the original LSTM architecture/dropout')
    model = create_model(cfg)
    model.load_state_dict(saved['model'], strict=True)
    return model, cfg, saved['provenance'], descriptor


def choose_lr(candidates):
    """Within <0.001 nat of the global minimum, select the smaller LR."""
    if len(candidates) != 3 or {r['learning_rate'] for r in candidates} != set(LR_GRID):
        raise ValueError('Complete all three learning rates before selection')
    if any(not math.isfinite(r['best_val_nll']) for r in candidates):
        raise ValueError('Non-finite validation result')
    best = min(r['best_val_nll'] for r in candidates)
    return min((r for r in candidates if r['best_val_nll'] - best < 0.001), key=lambda r: r['learning_rate'])


def run(run_dir, lr, seed, *, pilot=False, device='cuda', resume=None, stop_after_steps=None):
    if pilot and (stop_after_steps is None or not 1 <= stop_after_steps <= 82):
        raise ValueError('Pilot must stop within one epoch (1..82 updates)')
    cfg = settings(lr, seed, pilot=pilot, device=device)
    for path, digest in LOCKS.items():
        if file_hash(path) != digest:
            raise ValueError(f'Frozen W2 protocol changed: {path}')
    torch.set_num_threads(2)
    seed_everything(seed)
    model, model_config, old, descriptor = initialize()
    provenance = data_provenance(Path('.'), MANIFEST)
    if old['tokenizer_sha256'] != provenance['tokenizer_sha256']:
        raise ValueError('Warm-start tokenizer mismatch')
    if old['data_version'] != 'v2-grouped':
        raise ValueError('Expected v2 pretraining provenance')
    train = NextTokenDataset('train', manifest_path=MANIFEST)
    val = NextTokenDataset('val', manifest_path=MANIFEST)
    if (len(train), train.target_count, len(val), val.target_count, train.context_length) != (
        1299,
        27930,
        157,
        3300,
        128,
    ):
        raise ValueError('Dataset does not match the frozen W2 budget')
    provenance.update(source_provenance(Path('.'), schema=2))
    provenance.update(
        purpose='w2_pilot_not_experiment' if pilot else 'w2_lstm_finetune',
        initialization='Weights only; fresh optimizer/RNG/schedule',
        initialization_checkpoint_sha256=descriptor['checkpoint_sha256'],
        initialization_weights_sha256=WEIGHTS_SHA256,
        w2_design_sha256=file_hash('docs/w2/W2_DESIGN.md'),
        w2_metric_sha256=file_hash('evaluate/luc_bat.py'),
        target_budget=558600,
        update_budget=1640,
        test_opened=False,
    )
    result = train_model(
        model,
        train,
        build_dataloader(val, batch_size=16),
        cfg,
        run_dir,
        provenance,
        model_config,
        resume=resume,
        stop_after_steps=stop_after_steps,
    )
    if result['status'] in ('completed', 'already_completed'):
        if (result['state']['step'], result['state']['tokens_seen']) != (1640, 558600):
            raise ValueError('Actual training budget differs from locked protocol')
    best_path = Path(run_dir) / 'best.pt'
    if best_path.exists():
        best = load_checkpoint(best_path)
        write_json(
            Path(run_dir) / 'selected-checkpoint.json',
            {
                'pilot': pilot,
                'run_status': result['status'],
                'seed': seed,
                'learning_rate': lr,
                'best_val_nll': best['state']['best_val_loss'],
                'best_step': best['state']['step'],
                'best_targets_seen': best['state']['tokens_seen'],
                'best_at_budget_end': best['state']['step'] == 1640,
                'checkpoint': best_path.as_posix(),
                'checkpoint_sha256': file_hash(best_path),
                'train_config': asdict(cfg),
                'provenance': provenance,
            },
        )
    print(result['status'], result['state'], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--lr', type=float, required=True, choices=LR_GRID)
    p.add_argument('--seed', type=int, required=True, choices=SEEDS)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after-steps', type=int)
    a = p.parse_args()
    run(a.run_dir, a.lr, a.seed, pilot=a.pilot, device=a.device, resume=a.resume, stop_after_steps=a.stop_after_steps)


if __name__ == '__main__':
    main()

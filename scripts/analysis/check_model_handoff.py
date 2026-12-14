"""Check a parent checkpoint against a received train manifest on CPU."""

import argparse
from dataclasses import asdict
import platform
from pathlib import Path

import torch
import tokenizers
from torch.nn import functional as F

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json


def check(root, checkpoint, expected_hash, manifest_path, output):
    root, checkpoint, output = Path(root), Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if file_hash(checkpoint) != expected_hash:
        raise ValueError('Checkpoint checksum mismatch')
    manifest = read_json(root / manifest_path)
    saved = load_checkpoint(checkpoint)
    if saved['provenance']['tokenizer_sha256'] != manifest['tokenizer']['sha256']:
        raise ValueError('Checkpoint and dataset tokenizers differ')
    config = saved['model_config']
    data = NextTokenDataset('train', root, manifest_path=manifest_path)
    if (
        config['vocab_size'] != data.vocab_size
        or config['context_length'] != data.context_length
        or config['pad_token_id'] != data.special_token_ids['<pad>']
    ):
        raise ValueError('Model and data contracts differ')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = create_model(config).eval()
    model.load_state_dict(saved['model'], strict=True)
    parameters = sum(p.numel() for p in model.parameters())
    if not 10_000_000 <= parameters <= 30_000_000:
        raise ValueError('GPT parameter count is outside the course range')
    loader = build_dataloader(data, batch_size=2, seed=42)
    inventory = {'windows': 0, 'targets': 0, 'padding': 0, 'eos': 0}
    first = None
    for batch in loader:
        if first is None:
            first = batch
        inputs, labels = batch['input_ids'], batch['targets']
        assert inputs.dtype == labels.dtype == torch.long
        assert inputs.shape == labels.shape
        for x, y in zip(inputs, labels):
            valid = int(y.ne(-100).sum())
            assert torch.equal(x[1:valid], y[: valid - 1])
            assert x[valid:].eq(data.special_token_ids['<pad>']).all()
        inventory['windows'] += len(inputs)
        inventory['targets'] += int(labels.ne(-100).sum())
        inventory['padding'] += int(labels.eq(-100).sum())
        inventory['eos'] += int(labels.eq(data.special_token_ids['<eos>']).sum())
    assert inventory['targets'] == data.target_count
    logits = model(first['input_ids'])
    assert logits.shape == (*first['input_ids'].shape, data.vocab_size)
    assert torch.isfinite(logits).all()
    loss = F.cross_entropy(logits.reshape(-1, data.vocab_size), first['targets'].reshape(-1), ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(g.ne(0).any() for g in gradients)
    assert all(torch.equal(value, saved['model'][name]) for name, value in model.state_dict().items())
    receipt = {
        'checkpoint_sha256': expected_hash,
        'manifest_sha256': file_hash(root / manifest_path),
        'tokenizer_sha256': manifest['tokenizer']['sha256'],
        'model_config': asdict(model.config),
        'parameters': parameters,
        'state_tensors': len(model.state_dict()),
        'articles': data.article_count,
        'inventory': inventory,
        'logits_shape': list(logits.shape),
        'first_batch_targets': int(first['targets'].ne(-100).sum()),
        'first_batch_loss': float(loss.detach()),
        'strict_load': True,
        'finite_logits_loss_gradients': True,
        'weights_unchanged': True,
        'optimizer_steps': 0,
        'dropout_during_check': False,
        'quality_evaluation': False,
        'exact_training_resume_available': 'optimizer' in saved and 'rng' in saved,
        'runtime': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'tokenizers': tokenizers.__version__,
            'device': 'cpu',
            'precision': 'fp32',
            'threads': 2,
        },
        'source_hashes': {
            name: file_hash(root / name)
            for name in (
                'models/gpt.py',
                'data/next_token_dataset.py',
                'data/next_token_loader.py',
                'scripts/analysis/check_model_handoff.py',
            )
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'model-config.json', {'model_type': 'gpt', **asdict(model.config)})
    write_json(output / 'integration.json', receipt)
    print(
        f'PASS: {parameters:,} parameters; {inventory["targets"]} targets; finite forward/backward; no optimizer step'
    )
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.root, args.checkpoint, args.checkpoint_sha256, args.manifest, args.output)

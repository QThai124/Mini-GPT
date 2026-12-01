"""Batch document-local windows using the v1 padding contract."""

from functools import partial

import torch
from torch.utils.data import DataLoader

from .next_token_dataset import NextTokenDataset


def _collate_windows(samples, *, context_length, pad_id, ignore_index, dynamic_padding=False):
    if dynamic_padding:
        context_length = min(context_length, max(s['input_ids'].size(0) for s in samples))
    shape = (len(samples), context_length)
    inputs = torch.full(shape, pad_id, dtype=torch.long)
    targets = torch.full(shape, ignore_index, dtype=torch.long)
    for row, sample in enumerate(samples):
        length = sample["input_ids"].size(0)
        inputs[row, :length].copy_(sample["input_ids"])
        targets[row, :length].copy_(sample["targets"])
    return {"input_ids": inputs, "targets": targets}


def build_dataloader(dataset: NextTokenDataset, batch_size: int, *, seed: int = 42, num_workers: int = 0,
                     dynamic_padding: bool = False):
    """Create a train or evaluation loader without re-encoding the dataset."""
    if batch_size is None:
        raise ValueError("The v1 DataLoader requires a positive batch size")
    collate = partial(
        _collate_windows,
        context_length=dataset.context_length,
        pad_id=dataset.special_token_ids["<pad>"],
        ignore_index=dataset.ignore_index,
        dynamic_padding=dynamic_padding,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=dataset.split == "train",
        drop_last=False,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
    )

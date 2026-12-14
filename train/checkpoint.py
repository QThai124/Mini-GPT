"""Checkpoint writes are atomic; state uses weights-only-loadable types."""

import os
import random
from pathlib import Path

import numpy as np
import torch

from train.common import create_model, data_provenance


def rng_state():
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact CUDA resume requires the same visible GPU count")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    # Loading onto CPU keeps RNG byte tensors in the format restore_rng expects.
    return torch.load(path, map_location="cpu", weights_only=True)


def verified_checkpoint(path, root, manifest_path, device):
    """Load a model after checking the checkpoint's data and tokenizer provenance."""
    saved = load_checkpoint(path)
    actual = data_provenance(root, manifest_path)
    for key in ("data_version", "manifest_sha256", "tokenizer_sha256", "split_sha256", "context_length"):
        if saved["provenance"][key] != actual[key]:
            raise ValueError(f"Checkpoint/data mismatch: {key}")
    model = create_model(saved["model_config"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved

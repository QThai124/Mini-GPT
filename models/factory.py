"""Load a versioned JSON model config for the shared trainer."""

import json
from pathlib import Path

from torch import nn

from .gpt import GPTConfig, GPTLanguageModel
from .lstm import LSTMConfig, LSTMLanguageModel


def build_model(config_path: str | Path) -> nn.Module:
    """Construct a fresh model; loading a trained state_dict is the trainer's job."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    model_type = config.pop("model_type", None)
    if model_type == "lstm":
        return LSTMLanguageModel(LSTMConfig(**config))
    if model_type == "gpt":
        return GPTLanguageModel(GPTConfig(**config))
    raise ValueError(f"Unknown model_type: {model_type!r}")

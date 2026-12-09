"""Construct language models from a configuration mapping or a JSON file."""

from collections.abc import Mapping
import json
from pathlib import Path

from torch import nn

from .gpt import GPTConfig, GPTLanguageModel
from .lstm import LSTMConfig, LSTMLanguageModel


def create_model(config: Mapping) -> nn.Module:
    """Construct a fresh model without modifying the caller's configuration."""
    values = dict(config)
    model_type = values.pop("model_type", None)
    if model_type == "lstm":
        return LSTMLanguageModel(LSTMConfig(**values))
    if model_type == "gpt":
        return GPTLanguageModel(GPTConfig(**values))
    raise ValueError(f"Unknown model_type: {model_type!r}")


def build_model(config_path: str | Path) -> nn.Module:
    """Load a JSON configuration and construct a fresh model."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return create_model(config)

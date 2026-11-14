"""A next-token LSTM baseline compatible with A's DataLoader contract.

The dataset has already shifted targets one position. This model returns raw
logits only; the shared trainer computes cross entropy with ignore_index=-100.
Each forward call starts with a fresh recurrent state because dataset windows
are independent and may come from different Wikipedia articles.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LSTMConfig:
    vocab_size: int = 8192
    embedding_dim: int = 256
    hidden_size: int = 512
    num_layers: int = 2
    dropout: float = 0.1
    pad_token_id: int = 2

    def __post_init__(self) -> None:
        if self.vocab_size < 2 or self.embedding_dim < 1 or self.hidden_size < 1:
            raise ValueError("Vocabulary and model dimensions must be positive")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be a valid vocabulary ID")


class LSTMLanguageModel(nn.Module):
    """Predict the next token at every position of an independent window."""

    def __init__(self, config: LSTMConfig | None = None) -> None:
        super().__init__()
        self.config = config or LSTMConfig()
        self.embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.embedding_dim,
            padding_idx=self.config.pad_token_id,
        )
        self.lstm = nn.LSTM(
            input_size=self.config.embedding_dim,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            batch_first=True,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(self.config.hidden_size, self.config.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a torch.long tensor of shape [B, T]")
        # No hidden state is passed in or retained between independent windows.
        features, _ = self.lstm(self.embedding(input_ids))
        return self.output(features)

"""A small, causal Transformer decoder for next-token language modeling.

The dataset shifts targets by one token. This module returns raw logits;
the trainer computes cross entropy and ignores target value -100.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 8192
    context_length: int = 128
    n_layer: int = 4
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    pad_token_id: int = 2
    attention_backend: str = 'manual'
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if type(self.tie_embeddings) is not bool:
            raise ValueError('tie_embeddings must be a boolean')
        if self.attention_backend not in ('manual', 'sdpa'):
            raise ValueError('attention_backend must be manual or sdpa')
        if self.vocab_size < 2 or self.context_length < 1 or self.n_layer < 1:
            raise ValueError("vocab_size, context_length and n_layer must be positive")
        if self.n_head < 1 or self.n_embd < 1 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be positive and divisible by n_head")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be a valid vocabulary ID")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.attention_backend = config.attention_backend
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_length, config.context_length, dtype=torch.bool)).view(
                1, 1, config.context_length, config.context_length
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)
        q = q.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

        if self.attention_backend == 'sdpa':
            # Fixed policy: fused CUDA half precision for training, math for CPU/FP32.
            # Dropout must be explicitly zero in eval; SDPA does not infer module mode.
            backend = (
                SDPBackend.FLASH_ATTENTION
                if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
                else SDPBackend.MATH
            )
            with sdpa_kernel(backend):
                attended = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, dropout_p=self.attn_dropout.p if self.training else 0.0
                )
        else:
            scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~self.causal_mask[:, :, :steps, :steps], torch.finfo(scores.dtype).min)
            weights = self.attn_dropout(F.softmax(scores, dim=-1))
            attended = weights @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.resid_dropout(self.proj(attended))


class DecoderBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ff_norm = nn.LayerNorm(config.n_embd)
        self.ff = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ff(self.ff_norm(x))


class GPTLanguageModel(nn.Module):
    """Decoder-only LM; output-weight sharing is an explicit opt-in experiment."""

    def __init__(self, config: GPTConfig | None = None) -> None:
        super().__init__()
        self.config = config or GPTConfig()
        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.n_embd, padding_idx=self.config.pad_token_id
        )
        self.position_embedding = nn.Embedding(self.config.context_length, self.config.n_embd)
        self.embedding_dropout = nn.Dropout(self.config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(self.config) for _ in range(self.config.n_layer))
        self.final_norm = nn.LayerNorm(self.config.n_embd)
        self.lm_head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)
        if self.config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a torch.long tensor of shape [B, T]")
        steps = input_ids.size(1)
        if not 1 <= steps <= self.config.context_length:
            raise ValueError(f"sequence length must be in [1, {self.config.context_length}]")
        positions = torch.arange(steps, device=input_ids.device)
        x = self.embedding_dropout(self.token_embedding(input_ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

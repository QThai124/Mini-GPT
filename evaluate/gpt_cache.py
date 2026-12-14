"""Request-local GPT decoding cache; the training forward path is unchanged."""

import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.gpt import GPTLanguageModel


class GPTDecodeCache:
    """Reuse attention keys/values only while absolute positions stay unchanged.

    A sliding context changes every learned absolute position, so that case must
    rebuild the full window. No cache is stored on the model or shared by requests.
    Floating point operation shapes differ; logits are numerically, not bitwise,
    equivalent to a full forward pass.
    """

    def __init__(self, model, context_length):
        if not isinstance(model, GPTLanguageModel):
            raise ValueError('Decoding cache requires a project GPT model')
        if not 1 <= context_length <= model.config.context_length:
            raise ValueError('Invalid cache context length')
        self.model = model
        self.context_length = context_length
        self.reset()

    def reset(self):
        self.layers = [None] * len(self.model.blocks)
        self.length = 0

    @torch.no_grad()
    def forward(self, input_ids):
        """Consume an initial prefix or newly appended tokens; return last logits."""
        model = self.model
        if model.training:
            raise ValueError('Decoding cache is evaluation-only')
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or input_ids.size(0) != 1:
            raise ValueError('Cache expects one torch.long sequence [1,T]')
        steps = input_ids.size(1)
        if steps < 1 or self.length + steps > self.context_length:
            raise ValueError('Cache context exceeded; reset and rebuild the full sliding window')
        positions = torch.arange(self.length, self.length + steps, device=input_ids.device)
        x = model.embedding_dropout(model.token_embedding(input_ids) + model.position_embedding(positions))
        for index, block in enumerate(model.blocks):
            attention = block.attn
            batch, _, channels = x.shape
            q, k, v = attention.qkv(block.attn_norm(x)).split(channels, dim=-1)
            q, k, v = [t.view(batch, steps, attention.n_head, attention.head_dim).transpose(1, 2) for t in (q, k, v)]
            previous = self.layers[index]
            if previous is not None:
                k = torch.cat((previous[0], k), dim=2)
                v = torch.cat((previous[1], v), dim=2)
            self.layers[index] = (k, v)
            allowed = attention.causal_mask[:, :, self.length : self.length + steps, : self.length + steps]
            if attention.attention_backend == 'sdpa':
                fused = q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
                backend = SDPBackend.MATH
                mask, causal = allowed, False
                # PyTorch 2.10 Flash Attention rejects explicit masks. A fresh
                # prefix is square-causal; one appended query sees every key.
                # Multi-token appends need the offset mask and the math backend.
                if fused and (self.length == 0 or steps == 1):
                    backend = SDPBackend.FLASH_ATTENTION
                    mask, causal = None, self.length == 0
                # is_causal=True alone aligns a rectangular mask at the upper
                # left, which would hide the cached prefix from a new token.
                with sdpa_kernel(backend):
                    attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, dropout_p=0.0)
            else:
                scores = q @ k.transpose(-2, -1) / math.sqrt(attention.head_dim)
                scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
                attended = F.softmax(scores, dim=-1) @ v
            attended = attended.transpose(1, 2).contiguous().view(batch, steps, channels)
            x = x + attention.resid_dropout(attention.proj(attended))
            x = x + block.ff(block.ff_norm(x))
        self.length += steps
        return model.lm_head(model.final_norm(x[:, -1:]))[:, 0]

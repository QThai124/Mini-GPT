"""Opt-in diagnostic for amplifying the contribution of an original prefix.

The same frozen model scores the full sequence and BOS + generated history.
This is a continuation adaptation of context-aware decoding, not a trained LM
or a change to the default decoder. Cropped contexts and KV caching are excluded.
"""
import math
import torch
from torch import nn


def contrast_logits(conditional, without_prefix, alpha):
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    if conditional.shape != without_prefix.shape:
        raise ValueError('Mismatched logit shapes')
    if not torch.isfinite(conditional).all() or not torch.isfinite(without_prefix).all():
        raise ValueError('Expected finite model logits before sampling filters')
    if alpha == 0:
        return conditional
    return conditional + alpha * (conditional - without_prefix)


class PromptContrastModel(nn.Module):
    """Single-prompt adapter; all history tokens remain identical in both passes."""
    def __init__(self, model, prefix_ids, *, alpha=0.5):
        super().__init__()
        if not prefix_ids or not math.isfinite(alpha) or alpha < 0:
            raise ValueError('Invalid fixed prefix or contrast weight')
        self.base = model
        self.config = model.config
        self.prefix_ids = tuple(prefix_ids)
        self.alpha = alpha
        self.train(model.training)

    def forward(self, input_ids):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError('Only one fixed prompt per adapter')
        n = len(self.prefix_ids)
        if (input_ids.shape[1] < n or input_ids.shape[1] > self.config.context_length
                or tuple(input_ids[0, :n].tolist()) != self.prefix_ids):
            raise ValueError('Original prefix was changed or cropped')
        if self.training or self.base.training:
            raise ValueError('Contrast diagnostic is inference-only')
        full = self.base(input_ids)
        if self.alpha == 0:
            return full
        without_prefix = torch.cat((input_ids[:, :1], input_ids[:, n:]), dim=1)
        weak = self.base(without_prefix)
        result = full.clone()
        result[:, -1] = contrast_logits(full[:, -1], weak[:, -1], self.alpha)
        return result

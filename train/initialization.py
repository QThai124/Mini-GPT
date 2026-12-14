"""Explicit experimental initialization; existing model defaults are unchanged."""

import math
import torch
from torch import nn


def initialize_gpt_normal(model):
    """Normal(0,.02), zero biases and depth-scaled residual output projections.

    Shared weights are initialized once. Draws for an aliased output matrix
    are discarded so common layers start identically in tied/untied controls.
    The default independent-head path keeps its historical random draws.
    Call only on a new model before optimizer creation, never on resume.
    """
    if not hasattr(model, 'blocks') or not hasattr(model, 'token_embedding'):
        raise ValueError('Expected the project GPT model')
    with torch.no_grad():
        initialized = set()
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if id(module.weight) not in initialized:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    initialized.add(id(module.weight))
                else:
                    nn.init.normal_(torch.empty_like(module.weight), mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        std = 0.02 / math.sqrt(2 * len(model.blocks))
        for block in model.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.ff[2].weight, mean=0.0, std=std)
        model.token_embedding.weight[model.config.pad_token_id].zero_()

"""Next-token NLL and perplexity using exactly the dataset's scored targets."""

import math

import torch
from torch.nn import functional as F


def token_loss(logits, targets, ignore_index=-100):
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("Expected logits [B,T,V] and targets [B,T]")
    count = int((targets != ignore_index).sum().item())
    if count == 0:
        raise ValueError("No scored targets in batch")
    # FP32 cross entropy even when model inference uses BF16.
    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                           ignore_index=ignore_index, reduction="sum")
    if not torch.isfinite(loss):
        raise ValueError("Non-finite token loss")
    return loss, count


def sequence_loss(logits, targets, ignore_index=-100):
    """Sum per-example mean NLL, also return ordinary token NLL for reporting."""
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError('Expected logits [B,T,V] and targets [B,T]')
    counts = (targets != ignore_index).sum(dim=1)
    if (counts == 0).any():
        raise ValueError('Each sequence must contain a scored target')
    losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                             ignore_index=ignore_index, reduction='none').view_as(targets)
    nll = losses.sum()
    if not torch.isfinite(nll):
        raise ValueError('Non-finite sequence loss')
    return nll, int(counts.sum()), (losses.sum(dim=1) / counts).sum()


def metrics_from_totals(sum_nll, count):
    if count <= 0 or not math.isfinite(sum_nll):
        raise ValueError("Metrics need finite NLL and at least one scored token")
    mean = sum_nll / count
    if mean > 700:
        raise ValueError("Perplexity would overflow; inspect logits and training stability")
    return {"sum_nll": sum_nll, "n_scored_tokens": count,
            "mean_nll": mean, "perplexity": math.exp(mean)}


@torch.no_grad()
def evaluate(model, dataloader, *, device="cpu", expected_targets=None):
    was_training = model.training
    model.eval()
    sums, count = [], 0
    try:
        for batch in dataloader:
            x, y = (batch[key].to(device) for key in ("input_ids", "targets"))
            nll, valid = token_loss(model(x), y)
            sums.append(nll.item())
            count += valid
        if expected_targets is not None and count != expected_targets:
            raise ValueError(f"Scored {count} targets; manifest requires {expected_targets}")
        return metrics_from_totals(math.fsum(sums), count)
    finally:
        model.train(was_training)

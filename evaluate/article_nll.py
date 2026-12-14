"""Next-token NLL per article, and a paired bootstrap of the difference between two models.

Windows are those of ``data.next_token_dataset``: document-local, up to
``context_length`` scored targets each, in file order. The totals of a split
therefore equal those of ``scripts.analysis.heldout_nll`` for the same manifest and
checkpoint. Comparing two models is meaningful only when both read the same
split files with the same tokenizer, so every article has the same targets.
"""

import math
import random

import torch
from torch.nn import functional as F

from evaluate.metrics import metrics_from_totals


def window_articles(lengths, context_length):
    """Article index of each window, in dataset order."""
    owner = []
    for article, length in enumerate(lengths):
        owner.extend([article] * len(range(0, length - 1, context_length)))
    return owner


@torch.no_grad()
def article_sums(model, dataloader, owner, article_count, *, device="cpu", ignore_index=-100):
    """Summed NLL and scored-target count of each article."""
    sums, counts = [0.0] * article_count, [0] * article_count
    window = 0
    model.eval()
    for batch in dataloader:
        x, y = (batch[key].to(device) for key in ("input_ids", "targets"))
        losses = F.cross_entropy(
            model(x).float().flatten(0, 1), y.flatten(), ignore_index=ignore_index, reduction="none"
        ).view_as(y)
        if not torch.isfinite(losses).all():
            raise ValueError("Non-finite token loss")
        for row_loss, row_count in zip(losses.sum(dim=1).tolist(), (y != ignore_index).sum(dim=1).tolist()):
            sums[owner[window]] += row_loss
            counts[owner[window]] += int(row_count)
            window += 1
    if window != len(owner):
        raise ValueError(f"Scored {window} windows; the dataset has {len(owner)}")
    return sums, counts


def split_record(ids, sums, counts):
    return {
        **metrics_from_totals(math.fsum(sums), sum(counts)),
        "articles": [{"id": i, "targets": c, "sum_nll": s} for i, s, c in zip(ids, sums, counts)],
    }


def _paired(first, second, split):
    a, b = first["metrics"][split]["articles"], second["metrics"][split]["articles"]
    if [(r["id"], r["targets"]) for r in a] != [(r["id"], r["targets"]) for r in b]:
        raise ValueError(f"Split {split} does not score the same articles and targets in both reports")
    return [(x["sum_nll"], y["sum_nll"], x["targets"]) for x, y in zip(a, b)]


def _difference(rows):
    targets = sum(t for _, _, t in rows)
    return (math.fsum(x for x, _, _ in rows) - math.fsum(y for _, y, _ in rows)) / targets


def compare(first, second, *, resamples=10000, seed=0):
    """Mean NLL of ``first`` minus ``second`` per split and pooled, with 95% CIs over articles.

    Articles are resampled within each split; the pooled difference resamples
    every split at once, so each group keeps its size. Negative means ``first``
    predicts the text better. ``ppl_ratio`` is exp(difference).
    """
    splits = list(first["metrics"])
    if splits != list(second["metrics"]):
        raise ValueError("Reports score different splits")
    paired = {split: _paired(first, second, split) for split in splits}
    rng = random.Random(seed)
    draws = {split: [] for split in splits}
    pooled = []
    for _ in range(resamples):
        sample = {split: [rows[rng.randrange(len(rows))] for _ in rows] for split, rows in paired.items()}
        for split in splits:
            draws[split].append(_difference(sample[split]))
        pooled.append(_difference([row for rows in sample.values() for row in rows]))

    def summary(point, values):
        values = sorted(values)
        low, high = values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]
        verdict = "first lower" if high < 0 else "second lower" if low > 0 else "not clear"
        return {
            "difference": point,
            "ci95": [low, high],
            "ppl_ratio": math.exp(point),
            "ppl_ratio_ci95": [math.exp(low), math.exp(high)],
            "verdict": verdict,
        }

    return {
        "first": first["model"],
        "second": second["model"],
        "resamples": resamples,
        "seed": seed,
        "by_split": {split: summary(_difference(paired[split]), draws[split]) for split in splits},
        "pooled": summary(_difference([row for rows in paired.values() for row in rows]), pooled),
    }

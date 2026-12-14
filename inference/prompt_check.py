"""Out-of-domain warning: how surprising the prompt itself is to the model.

The statistic is the mean negative log-likelihood (nats per token) of the
prompt tokens after ``<bos>``, with trailing spaces removed as generation does.
Short prompts are more surprising than long ones, so each model has one
threshold per prompt-length bucket, set on its own validation split by
``scripts/analysis/calibrate_prompt_check.py`` and stored in ``prompt_thresholds.json``
under the SHA-256 of the model weights. A model without an entry gets no
warning rather than a guess. A prompt of three or more lowercase words without
one Vietnamese letter is flagged as well.

A likelihood ratio against a broader reference model was tried and dropped: on
prompts written for this check it flagged fewer out-of-domain prompts and more
encyclopedic ones than the plain NLL.
"""

import json
from pathlib import Path
import re

import torch

THRESHOLDS = Path(__file__).with_name("prompt_thresholds.json")
# Prompt length in tokens: 1-3, 4-6, 7-12, 13-24, 25 and more.
BUCKETS = ((1, 3), (4, 6), (7, 12), (13, 24), (25, None))


def bucket_index(tokens):
    for index, (low, high) in enumerate(BUCKETS):
        if tokens >= low and (high is None or tokens <= high):
            return index
    raise ValueError("A prompt needs at least one token")


@torch.no_grad()
def prompt_nll(model, tokenizer, prompt, *, special_ids, device="cpu", context_length):
    """Mean NLL of the prompt tokens after ``<bos>``; None for an empty prompt.

    Only the first ``context_length - 1`` tokens are scored: the opening is what
    shows whether the text resembles the training data.
    """
    text = prompt.rstrip(" ")
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        return None
    if not set(ids).isdisjoint(special_ids.values()):
        raise ValueError("Prompt must encode control-token spellings as ordinary text")
    scored = ids[: context_length - 1]
    x = torch.tensor([[special_ids["<bos>"], *scored]], dtype=torch.long, device=torch.device(device))
    was_training = model.training
    model.eval()
    try:
        out = model(x)
        logits = (out[0] if isinstance(out, tuple) else out)[0, :-1].float()
    finally:
        model.train(was_training)
    nll = -torch.log_softmax(logits, dim=-1)[torch.arange(len(scored)), torch.tensor(scored)]
    return {"tokens": len(scored), "mean_nll": float(nll.double().mean()), "truncated": len(ids) > len(scored)}


def load_thresholds(path=THRESHOLDS):
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if [list(b) for b in data.get("buckets", [])] != [list(b) for b in BUCKETS]:
        raise ValueError("Prompt thresholds were set for other length buckets")
    return data.get("models", {})


def lacks_vietnamese_letters(prompt, min_words=3):
    """At least ``min_words`` lowercase words and not one letter outside ASCII.

    This catches English and Vietnamese typed without accents, which the NLL
    alone misses because Vietnamese Wikipedia quotes English often enough.
    Capitalized words do not count towards ``min_words``: many articles open
    with a foreign name such as "Gaius Julius Caesar".
    """
    words = re.findall(r"[^\W\d_]+", prompt)
    return all(word.isascii() for word in words) and sum(word.islower() for word in words) >= min_words


def warning_text(check):
    """One Vietnamese sentence for the demo, or "" when there is nothing to warn about."""
    if not check or not check["out_of_domain"]:
        return ""
    details = []
    if "surprising" in check["reasons"]:
        details.append(
            f"khó đoán hơn {check['quantile']:.0%} đoạn mở đầu trong tập val của mô hình: "
            f"{check['mean_nll']:.2f} > {check['threshold']:.2f} nat/token"
        )
    if "no_vietnamese_letters" in check["reasons"]:
        details.append("không có chữ tiếng Việt có dấu")
    return f"Đoạn mở đầu khác kiểu văn bản mô hình đã học ({'; '.join(details)}); văn bản sinh có thể kém."


def judge(score, entry, prompt):
    """Reasons to warn about ``prompt``: an NLL above the model's threshold, or no Vietnamese letters."""
    if score is None or entry is None:
        return None
    index = bucket_index(score["tokens"])
    threshold = entry["thresholds"][index]
    reasons = []
    if score["mean_nll"] > threshold:
        reasons.append("surprising")
    if lacks_vietnamese_letters(prompt):
        reasons.append("no_vietnamese_letters")
    return {
        **score,
        "bucket": list(BUCKETS[index]),
        "threshold": threshold,
        "quantile": entry["quantile"],
        "reasons": reasons,
        "out_of_domain": bool(reasons),
    }

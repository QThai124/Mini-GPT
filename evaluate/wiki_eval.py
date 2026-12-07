"""Encyclopedic evaluation: fact cloze by log-probability and continuation checks.

A cloze item is a prompt such as "Paris là thủ đô của" with one correct and
several distractor continuations (" Pháp", " Đức", ...). The model chooses the
candidate with the highest total log-probability; chance is 1/len(candidates).
Distractors are the gold answers of other items in the same block, so how
often an answer is right does not depend on how common it is.
"""

import re
import unicodedata

import torch


def _logits(model, ids, device):
    out = model(torch.tensor([ids], dtype=torch.long, device=device))
    return (out[0] if isinstance(out, tuple) else out)[0].float()


@torch.no_grad()
def choice_logprobs(model, tokenizer, prompt, candidates, *, special_ids, device="cpu", context_length=None):
    """Total log-probability and token count of each candidate after ``prompt``."""
    bos = special_ids["<bos>"]
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    limit = context_length or getattr(getattr(model, "config", None), "context_length", None)
    was_training = model.training
    model.eval()
    try:
        scores = []
        for candidate in candidates:
            if not candidate.startswith(" ") or candidate != candidate.rstrip():
                raise ValueError(f"Candidate must start with one space and not end with one: {candidate!r}")
            full = tokenizer.encode(prompt + candidate, add_special_tokens=False).ids
            if full[:len(prompt_ids)] != prompt_ids or len(full) == len(prompt_ids):
                raise ValueError(f"Prompt and candidate do not split at a token boundary: {candidate!r}")
            ids = [bos, *full]
            if limit is not None and len(ids) > limit:
                raise ValueError("Prompt and candidate exceed the model context")
            log_probs = torch.log_softmax(_logits(model, ids, device), dim=-1)
            start = 1 + len(prompt_ids)
            total = sum(float(log_probs[position - 1, ids[position]]) for position in range(start, len(ids)))
            scores.append({"logprob": total, "tokens": len(ids) - start})
        return scores
    finally:
        model.train(was_training)


def score_item(item, scores):
    """Rank of the gold candidate (1 = best); ties count against the gold answer."""
    gold = item["answer_index"]
    values = [s["logprob"] for s in scores]
    rank = 1 + sum(value >= values[gold] for i, value in enumerate(values) if i != gold)
    per_token = [s["logprob"] / s["tokens"] for s in scores]
    rank_per_token = 1 + sum(value >= per_token[gold] for i, value in enumerate(per_token) if i != gold)
    return {"id": item["id"], "relation": item["relation"], "rank": rank, "correct": rank == 1,
            "correct_per_token": rank_per_token == 1, "scores": scores}


def calibrated_scores(scores, prior_scores):
    """Pointwise mutual information with the subject: log P(c | prompt) - log P(c | prior prompt).

    The prior prompt names the relation but not the subject, so a candidate that is
    merely frequent gains nothing; with no subject information every score is 0 and
    the tie counts against the gold answer.
    """
    if len(scores) != len(prior_scores):
        raise ValueError("Scores and prior scores must cover the same candidates")
    return [{"logprob": s["logprob"] - p["logprob"], "tokens": s["tokens"]} for s, p in zip(scores, prior_scores)]


def starts_with_answer(continuation, answer):
    """True when the text begins with the whole answer, not a longer word ("Ba Lan" vs "Ba Lanh")."""
    if not continuation.startswith(answer):
        return False
    rest = continuation[len(answer):]
    return not rest or not rest[0].isalnum()


def greedy_answer(model, tokenizer, prompt, answer, *, special_ids, device="cpu", context_length):
    """Open-vocabulary check: does plain greedy decoding write the gold answer first?"""
    from evaluate.generation import GenerationConfig, generate
    answer_tokens = len(tokenizer.encode(prompt + answer, add_special_tokens=False).ids) - \
        len(tokenizer.encode(prompt, add_special_tokens=False).ids)
    config = GenerationConfig(max_new_tokens=answer_tokens + 2, greedy=True, context_length=context_length,
                              heal_trailing_space=True)
    continuation = generate(model, tokenizer, prompt, config, special_ids=special_ids, device=device)["continuation"]
    return {"greedy_continuation": continuation, "greedy_correct": starts_with_answer(continuation, answer)}


def summarize_cloze(results):
    """Accuracy, MRR and chance (mean of 1 / number of candidates) overall and per relation."""
    def block(rows):
        n = len(rows)
        summary = {"items": n, "accuracy": sum(r["correct"] for r in rows) / n,
                   "accuracy_per_token": sum(r["correct_per_token"] for r in rows) / n,
                   "mean_reciprocal_rank": sum(1 / r["rank"] for r in rows) / n,
                   "chance": sum(1 / len(r["scores"]) for r in rows) / n}
        if all("greedy_correct" in r for r in rows):
            summary["greedy_top1"] = sum(r["greedy_correct"] for r in rows) / n
        return summary
    relations = sorted({r["relation"] for r in results})
    return {"all": block(results),
            "by_relation": {name: block([r for r in results if r["relation"] == name]) for name in relations},
            "per_item": {r["id"]: float(r["correct"]) for r in results}}


# Stub-article openings that the training text over-represents. A continuation
# that describes the subject with one of these types, when the subject is not of
# that type, is "off-template".
STUB_TYPES = {
    # "bộ" is a taxonomic order only before a group of living things: not "bộ phim", "bộ luật".
    "species": re.compile(r"\blà (?:một |1 )?(?:loài|chi|họ|phân họ|giống|bộ (?:cá|côn trùng|thú|chim|bò sát|"
                          r"lưỡng cư|nhện|giáp xác|động vật|thực vật|nấm|tảo|rêu))\b"),
    "commune": re.compile(r"\blà (?:một |1 )?(?:xã|phường|thị trấn|huyện|làng|thôn|ấp)\b"),
    "region": re.compile(r"\blà (?:một |1 )?(?:tỉnh(?! lỵ)|quận|thị xã|tiểu bang|khu vực hành chính)\b"),
    "city": re.compile(r"\blà (?:một |1 )?thành phố\b"),
    "comune": re.compile(r"\blà (?:một |1 )?đô thị\b"),
    "asteroid": re.compile(r"\b(?:tiểu hành tinh|vành đai chính)\b"),
    "film": re.compile(r"\blà (?:một |1 )?(?:bộ )?phim\b"),
}
# Types that are correct for a prompt group and therefore never off-template.
# A type is also correct when it names the subject's own kind ("bộ phim" for a film).
ALLOWED_TYPES = {"city": {"city", "comune"}}


def first_sentence(text):
    text = text.strip()
    match = re.search(r"(?<=[.!?…])\s|\n", text)
    return text[:match.start()] if match else text


def off_template(continuation, group, kind=None):
    """Stub types named in the first sentence that are wrong for ``group`` and for the subject's ``kind``."""
    sentence = unicodedata.normalize("NFC", first_sentence(continuation))
    allowed = set(ALLOWED_TYPES.get(group, set()))
    if kind:
        allowed |= {name for name, pattern in STUB_TYPES.items() if pattern.search(f"là {kind}")}
    return sorted(name for name, pattern in STUB_TYPES.items() if name not in allowed and pattern.search(sentence))


def repeated_ngram_ratio(text, n=4):
    """Share of word n-grams that already occurred earlier in the same text."""
    words = text.split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    seen, repeated = set(), 0
    for gram in grams:
        repeated += gram in seen
        seen.add(gram)
    return repeated / len(grams)


def continuation_checks(prompt, continuation, group, kind=None):
    # Prompts end in "là", so the stub pattern spans prompt and continuation.
    return {"off_template": off_template(prompt + continuation, group, kind),
            "repeated_4gram_ratio": repeated_ngram_ratio(prompt + continuation),
            "replacement_characters": continuation.count("�")}


def summarize_continuations(rows):
    n = len(rows)
    return {"outputs": n,
            "off_template_rate": sum(bool(r["off_template"]) for r in rows) / n,
            "mean_repeated_4gram_ratio": sum(r["repeated_4gram_ratio"] for r in rows) / n,
            "outputs_with_replacement_characters": sum(r["replacement_characters"] > 0 for r in rows)}


def mean_by(values, groups):
    """Mean of ``values`` {key: number} within each group, ``groups`` {key: group}."""
    totals = {}
    for key, value in values.items():
        totals.setdefault(groups[key], []).append(value)
    return {group: sum(v) / len(v) for group, v in totals.items()}


def verdict(intervals):
    """A difference is clear only when every interval lies on one side of zero."""
    if all(i["low"] > 0 for i in intervals):
        return "first higher"
    if all(i["high"] < 0 for i in intervals):
        return "first lower"
    return "no clear difference"


def compare_reports(first, second, *, scoring="raw", resamples=10000, seed=0):
    """``first`` minus ``second`` on one split of one data file, with paired bootstrap 95 % intervals.

    Cloze: accuracy by item and by block (items of a block share candidates);
    greedy top-1 for the raw scoring. Generate: off-template rate by prompt, each
    prompt the mean over its decoding profiles (lower is better). A difference is
    called clear only when every interval of the metric lies on one side of zero.
    """
    from evaluate.wiki_review import decoding_profiles, paired_bootstrap

    for key in ("task", "data_sha256", "split"):
        if first[key] != second[key]:
            raise ValueError(f"Reports differ in {key}")
    if first.get("limit") is not None or second.get("limit") is not None:
        raise ValueError("Compare full runs only")

    out = {"first": first["bundle"], "second": second["bundle"], "split": first["split"], "task": first["task"]}
    if first["task"] == "cloze":
        blocks = {item["id"]: item["block"] for item in first["items"]}
        if blocks != {item["id"]: item["block"] for item in second["items"]}:
            raise ValueError("Reports cover different items")
        a = {r["id"]: float(r["correct"]) for r in first["results"][scoring]}
        b = {r["id"]: float(r["correct"]) for r in second["results"][scoring]}
        out["scoring"] = scoring
        out["accuracy_by_item"] = paired_bootstrap(a, b, resamples, seed)
        out["accuracy_by_block"] = paired_bootstrap(mean_by(a, blocks), mean_by(b, blocks), resamples, seed)
        out["verdict"] = verdict([out["accuracy_by_item"], out["accuracy_by_block"]])
        if scoring == "raw":
            a = {r["id"]: float(r["greedy_correct"]) for r in first["results"]["raw"]}
            b = {r["id"]: float(r["greedy_correct"]) for r in second["results"]["raw"]}
            out["greedy_top1_by_item"] = paired_bootstrap(a, b, resamples, seed)
    else:
        # The context length is each model's own; every other decoding setting must match.
        if decoding_profiles(first) != decoding_profiles(second):
            raise ValueError("Decoding profiles differ")
        keys = lambda report: {(o["id"], o["profile"]): float(bool(o["off_template"])) for o in report["outputs"]}
        a, b = keys(first), keys(second)
        if a.keys() != b.keys():
            raise ValueError("Reports cover different prompts or profiles")
        prompt_of = {key: key[0] for key in a}
        out["off_template_by_prompt"] = paired_bootstrap(mean_by(a, prompt_of), mean_by(b, prompt_of), resamples, seed)
        out["verdict"] = verdict([out["off_template_by_prompt"]])
    return out


def compare_profiles(report, first, second, *, resamples=10000, seed=0):
    """Two groups of decoding profiles of one generate report, ``first`` minus ``second``.

    Each prompt counts once: its off-template rate is the mean over the group's
    profiles (for example three seeds of one setting). Paired bootstrap by prompt.
    """
    from evaluate.wiki_review import paired_bootstrap

    if report["task"] != "generate" or report.get("limit") is not None:
        raise ValueError("Compare profiles of a full generate report only")
    first, second = list(first), list(second)
    missing = [name for name in first + second if name not in report["profiles"]]
    if missing or not first or not second or set(first) & set(second):
        raise ValueError(f"Profiles must be two disjoint, non-empty groups of the report's profiles: {missing}")

    def rates(names):
        values = {(o["id"], o["profile"]): float(bool(o["off_template"]))
                  for o in report["outputs"] if o["profile"] in names}
        return mean_by(values, {key: key[0] for key in values})

    a, b = rates(first), rates(second)
    per_profile = {}
    for name in first + second:
        rows = [o for o in report["outputs"] if o["profile"] == name]
        per_profile[name] = sum(bool(o["off_template"]) for o in rows) / len(rows)
    out = {"bundle": report["bundle"], "split": report["split"], "data_sha256": report["data_sha256"],
           "first": first, "second": second, "off_template_rate_by_profile": per_profile,
           "off_template_by_prompt": paired_bootstrap(a, b, resamples, seed)}
    out["verdict"] = verdict([out["off_template_by_prompt"]])
    return out

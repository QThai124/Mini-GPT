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

from evaluate.generation import NOT_SUPERLATIVE, number_words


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


# Symbols that encyclopedic prose rarely uses; markup or code fragments show up here.
JUNK_SYMBOLS = re.compile(r"[<>#=%{}\[\]|@^~\\]")


def kind_hit(continuation, kind):
    """Whether the first sentence names the subject's kind, read from its source sentence.

    None when the prompt has no kind or only "khác" (other).
    """
    if not kind or kind == "khác":
        return None
    sentence = unicodedata.normalize("NFC", first_sentence(continuation)).lower()
    return unicodedata.normalize("NFC", kind).lower() in sentence


def continuation_checks(prompt, continuation, group, kind=None):
    # Prompts end in "là", so the stub pattern spans prompt and continuation.
    return {"off_template": off_template(prompt + continuation, group, kind),
            "repeated_4gram_ratio": repeated_ngram_ratio(prompt + continuation),
            "replacement_characters": continuation.count("�"),
            "kind_hit": kind_hit(continuation, kind),
            "junk_symbols": len(JUNK_SYMBOLS.findall(continuation))}


# Details a reader can check against the passage. "<word> nhất" is a superlative ("lớn nhất", "nổi tiếng nhất"),
# except where "nhất" belongs to another word ("thống nhất", "nhất định", ", nhất là").
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SUPERLATIVE = re.compile(r"(?<!\w)(\w+) nhất(?!\w)(?! (?:định|quán|trí|thời|loạt|thiết)(?!\w))")
# A number left out where the sentence needs one: "diện tích khoảng .", "khoảng  và".
_NUMBER_GAP = re.compile(r"\S {2,}\S|(?<!\w)(?:khoảng|đạt|cộng) ?[.,;:)]")
_FIRST = re.compile(r"(?<!\w)đầu tiên(?!\w)")
ONE_OF = "một trong những"


def _digits(text):
    return [re.sub(r"\D", "", number) for number in _NUMBER.findall(text)]


def _contains(text, phrase):
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def passage_details(continuation, passage, prompt=""):
    """Numbers, superlatives and "một trong những" in ``continuation`` that ``passage`` does not have.

    Numbers are compared by their digits ("1.000" is "1000") and may also come
    from the prompt. ``unsupported_detail`` is whether any of the three is
    missing from the passage; without a passage there is nothing to check
    against and it is False. A number the passage has, but never after the
    word it follows here ("thế kỷ 1756" from "năm 1756"), is also listed as
    misplaced; that list is reported, not counted in ``unsupported_detail``.
    """
    if not passage:
        return {"details": None, "unsupported_detail": False}
    text = unicodedata.normalize("NFC", continuation).lower()
    source = unicodedata.normalize("NFC", passage).lower()
    known = set(_digits(source)) | set(_digits(unicodedata.normalize("NFC", prompt)))
    numbers = _digits(text)
    pairs = {(word, re.sub(r"\D", "", number)) for word, number in number_words(source)}
    placed = [(word, re.sub(r"\D", "", number)) for word, number in number_words(text)]
    superlatives = [f"{m.group(1)} nhất" for m in _SUPERLATIVE.finditer(text) if m.group(1) not in NOT_SUPERLATIVE]
    superlatives += ["đầu tiên"] * len(_FIRST.findall(text))
    details = {"numbers": numbers, "unsupported_numbers": [n for n in numbers if n not in known],
               "superlatives": superlatives,
               "unsupported_superlatives": [w for w in superlatives if not _contains(source, w)],
               "one_of": ONE_OF in text,
               "unsupported_one_of": ONE_OF in text and ONE_OF not in source and "một trong các" not in source,
               "misplaced_numbers": [n for word, n in placed
                                     if n in {m for _, m in pairs} and (word, n) not in pairs],
               "number_gaps": len(_NUMBER_GAP.findall(continuation))}
    unsupported = bool(details["unsupported_numbers"] or details["unsupported_superlatives"]
                       or details["unsupported_one_of"])
    return {"details": details, "unsupported_detail": unsupported}


def summarize_continuations(rows):
    n = len(rows)
    hits = [r["kind_hit"] for r in rows if r.get("kind_hit") is not None]
    return {"outputs": n,
            "off_template_rate": sum(bool(r["off_template"]) for r in rows) / n,
            "mean_repeated_4gram_ratio": sum(r["repeated_4gram_ratio"] for r in rows) / n,
            "outputs_with_replacement_characters": sum(r["replacement_characters"] > 0 for r in rows),
            "outputs_with_kind": len(hits), "kind_hit_rate": sum(hits) / len(hits) if hits else None,
            "outputs_with_junk_symbols": sum(r.get("junk_symbols", 0) > 0 for r in rows),
            **(detail_summary(rows) if all("unsupported_detail" in r for r in rows) else {})}


def detail_summary(rows):
    """Counts of ``passage_details`` over outputs that had a passage."""
    checked = [r["details"] for r in rows if r["details"] is not None]
    return {"outputs_with_passage": len(checked),
            "outputs_with_unsupported_detail": sum(r["unsupported_detail"] for r in rows),
            "outputs_with_unsupported_number": sum(bool(d["unsupported_numbers"]) for d in checked),
            "outputs_with_unsupported_superlative": sum(bool(d["unsupported_superlatives"]) for d in checked),
            "outputs_with_unsupported_one_of": sum(d["unsupported_one_of"] for d in checked),
            "outputs_with_misplaced_number": sum(bool(d.get("misplaced_numbers")) for d in checked),
            "outputs_with_number_gap": sum(d.get("number_gaps", 0) > 0 for d in checked),
            "numbers": sum(len(d["numbers"]) for d in checked),
            "unsupported_numbers": sum(len(d["unsupported_numbers"]) for d in checked),
            "superlatives": sum(len(d["superlatives"]) for d in checked),
            "unsupported_superlatives": sum(len(d["unsupported_superlatives"]) for d in checked)}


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
    prompt the mean over its decoding profiles (lower is better); when both
    reports have them, also the repeated 4-gram ratio and the kind hit (prompts
    with a known kind only), each with its own verdict. A difference is called
    clear only when every interval of the metric lies on one side of zero.
    """
    from evaluate.wiki_review import decoding_profiles, paired_bootstrap

    for key in ("task", "data_sha256", "split"):
        if first[key] != second[key]:
            raise ValueError(f"Reports differ in {key}")
    subset = lambda report: report.get("subset") and (report["subset"]["sha256"], report["subset"]["key"])
    if subset(first) != subset(second):
        raise ValueError("Reports cover different prompt subsets")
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
        rows = first["outputs"] + second["outputs"]

        def means(report, value, keep=lambda o: True):
            values = {(o["id"], o["profile"]): value(o) for o in report["outputs"] if keep(o)}
            return mean_by(values, {key: key[0] for key in values})

        if all("repeated_4gram_ratio" in o for o in rows):
            repeated = lambda o: o["repeated_4gram_ratio"]
            out["repeated_4gram_by_prompt"] = paired_bootstrap(means(first, repeated), means(second, repeated),
                                                               resamples, seed)
            out["repeated_4gram_verdict"] = verdict([out["repeated_4gram_by_prompt"]])
        if all("kind_hit" in o for o in rows) and any(o["kind_hit"] is not None for o in rows):
            known, hit = (lambda o: o["kind_hit"] is not None), (lambda o: float(o["kind_hit"]))
            out["kind_hit_by_prompt"] = paired_bootstrap(means(first, hit, known), means(second, hit, known),
                                                         resamples, seed)
            out["kind_hit_verdict"] = verdict([out["kind_hit_by_prompt"]])
    return out


def compare_profiles(report, first, second, *, resamples=10000, seed=0):
    """Two groups of decoding profiles of one generate report, ``first`` minus ``second``.

    Each prompt counts once: its off-template rate is the mean over the group's
    profiles (for example three seeds of one setting). Paired bootstrap by prompt.
    The repeated 4-gram ratio is compared the same way, and, when the report has
    them, the kind hit (prompts with a known kind only) and outputs with junk symbols.
    ``verdict`` stays the off-template verdict.
    """
    from evaluate.wiki_review import paired_bootstrap

    if report["task"] != "generate" or report.get("limit") is not None:
        raise ValueError("Compare profiles of a full generate report only")
    first, second = list(first), list(second)
    missing = [name for name in first + second if name not in report["profiles"]]
    if missing or not first or not second or set(first) & set(second):
        raise ValueError(f"Profiles must be two disjoint, non-empty groups of the report's profiles: {missing}")

    def by_prompt(names, value, keep=lambda o: True):
        values = {(o["id"], o["profile"]): value(o) for o in report["outputs"] if o["profile"] in names and keep(o)}
        return mean_by(values, {key: key[0] for key in values})

    def by_profile(value, keep=lambda o: True):
        result = {}
        for name in first + second:
            rows = [value(o) for o in report["outputs"] if o["profile"] == name and keep(o)]
            result[name] = sum(rows) / len(rows) if rows else None
        return result

    def contrast(value, keep=lambda o: True):
        return paired_bootstrap(by_prompt(first, value, keep), by_prompt(second, value, keep), resamples, seed)

    off = lambda o: float(bool(o["off_template"]))
    out = {"bundle": report["bundle"], "split": report["split"], "data_sha256": report["data_sha256"],
           "subset": report.get("subset"), "first": first, "second": second,
           "off_template_rate_by_profile": by_profile(off), "off_template_by_prompt": contrast(off)}
    out["verdict"] = verdict([out["off_template_by_prompt"]])
    rows = [o for o in report["outputs"] if o["profile"] in first + second]
    if all("repeated_4gram_ratio" in o for o in rows):
        repeated = lambda o: o["repeated_4gram_ratio"]
        out["mean_repeated_4gram_ratio_by_profile"] = by_profile(repeated)
        out["repeated_4gram_by_prompt"] = contrast(repeated)
        out["repeated_4gram_verdict"] = verdict([out["repeated_4gram_by_prompt"]])
    if all("kind_hit" in o for o in rows):
        known = lambda o: o["kind_hit"] is not None
        hit = lambda o: float(o["kind_hit"])
        out["kind_hit_rate_by_profile"] = by_profile(hit, known)
        if any(known(o) for o in rows):
            out["kind_hit_by_prompt"] = contrast(hit, known)
            out["kind_hit_verdict"] = verdict([out["kind_hit_by_prompt"]])
    if all("junk_symbols" in o for o in rows):
        out["outputs_with_junk_symbols_by_profile"] = {
            name: sum(o["junk_symbols"] > 0 for o in rows if o["profile"] == name) for name in first + second}
    if all("replacement_characters" in o for o in rows):
        out["outputs_with_replacement_characters_by_profile"] = {
            name: sum(o["replacement_characters"] > 0 for o in rows if o["profile"] == name) for name in first + second}
    if all("unsupported_detail" in o for o in rows):
        detail = lambda o: float(o["unsupported_detail"])
        out["unsupported_detail_rate_by_profile"] = by_profile(detail)
        out["unsupported_detail_by_prompt"] = contrast(detail)
        out["unsupported_detail_verdict"] = verdict([out["unsupported_detail_by_prompt"]])
    return out

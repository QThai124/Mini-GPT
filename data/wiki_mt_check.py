"""Find poorly translated Wikipedia articles among the v4 candidates.

Much of Vietnamese Wikipedia was translated by machine, and an earlier broad
selection was rejected because many such articles read badly. This module

* ``sample``: draws a labelling sample stratified by popularity tier, Việt Nam
  relation and stub type, with an excerpt of each cleaned article;
* ``score``: computes surface features for every candidate;
* ``cells``: counts the candidate population of each sampling cell, so that
  rates measured on the stratified sample can be weighted back to it;
* ``evaluate``: measures how well each feature, and a logistic rule checked by
  leave-one-out, separates the articles labelled ``mt`` from those labelled
  ``clean``.

Labels are ``clean`` (reads as natural Vietnamese prose), ``mt`` (clear signs of
poor translation: calqued word order, wrong word senses, untranslated
fragments, garbled sentences) and ``other`` (lists, tables, residue or another
language). Inputs are only read; outputs are new files.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

TIERS = ((0, 0), (1, 4), (5, 19), (20, None))
EXCERPT_CHARS = 2000
STUBS = ("species", "commune", "region", "asteroid", "film", "comune")

ENGLISH = frozenset(
    "the of and in is was to for with by on from as at which that are were be this an or it its "
    "has have had not but also who their they".split()
)
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
NO_PRONOUN = re.compile(r"(?:^|[.!?]\s+|,\s+)Nó\b|\bnó\b")
PASSIVE_BY = re.compile(r"\bđược\s+(?:\w+\s+){1,3}bởi\b")
BAD_SPACING = re.compile(r"\s[,.;:](?!\d)|[,;](?=[^\s\d\"”’)])|\(\s*[,;]?\s*\)")
VIETNAMESE_MARK = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]")


def h(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def tier_of(popularity):
    return next(i for i, (lo, hi) in enumerate(TIERS) if popularity >= lo and (hi is None or popularity <= hi))


def excerpt(text, limit=EXCERPT_CHARS):
    """The first ``limit`` characters of the text, cut back to the last space."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[: cut.rfind(" ")] if " " in cut else cut


def features(text):
    """Surface signs of translation trouble, each a rate per word or per sentence."""
    text = unicodedata.normalize("NFC", text)
    words = WORD.findall(text)
    n = max(len(words), 1)
    lower = [w.casefold() for w in words]
    sentences = [s for s in SENTENCE.split(text) if s.strip()]
    ascii_words = [w for w in lower if w.isascii() and len(w) >= 3]
    return {
        "english": sum(w in ENGLISH for w in lower) / n,
        "no_pronoun": len(NO_PRONOUN.findall(text)) / n * 1000,
        "passive_by": len(PASSIVE_BY.findall(text)) / max(len(sentences), 1),
        "bad_spacing": len(BAD_SPACING.findall(text)) / n * 1000,
        "unmarked": sum(not VIETNAMESE_MARK.search(w) for w in lower if not w.isascii() or len(w) >= 2) / n,
        "ascii_long": len(ascii_words) / n,
        "sentence_words": n / max(len(sentences), 1),
        "capitalized": sum(w[:1].isupper() for w in words) / n,
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_index(scan, popularity):
    pop = {r["id"]: r["popularity"] for r in read_jsonl(popularity)}
    return {
        r["id"]: {**r, "popularity": pop[r["id"]]}
        for r in read_jsonl(Path(scan) / "inventory.jsonl")
        if r["status"] == "candidate"
    }


def stratified(index, count, seed):
    """``count`` ids spread evenly over tier x Việt Nam x stub cells; a short cell's share goes to the others."""
    cells = defaultdict(list)
    for article_id, row in index.items():
        cells[(tier_of(row["popularity"]), row["vietnam"], row["stub"] in STUBS)].append(article_id)
    for ids in cells.values():
        ids.sort(key=lambda i: h("mt-sample", seed, i))
    chosen, keys = [], sorted(cells)
    while len(chosen) < count and any(cells[k] for k in keys):
        for key in keys:
            if cells[key] and len(chosen) < count:
                chosen.append(cells[key].pop(0))
    return chosen


def run_sample(args):
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")
    index = candidate_index(args.scan, args.popularity)
    chosen = set(stratified(index, args.count, args.seed))
    rows = {}
    for article in read_jsonl(Path(args.scan) / "candidates.jsonl"):
        if article["id"] in chosen:
            meta = index[article["id"]]
            rows[article["id"]] = {
                "id": article["id"],
                "title": article["title"],
                "url": article["url"],
                "popularity": meta["popularity"],
                "tier": tier_of(meta["popularity"]),
                "vietnam": meta["vietnam"],
                "stub": meta["stub"],
                "chars": meta["chars"],
                "excerpt": excerpt(article["text"]),
            }
    ordered = sorted(rows.values(), key=lambda r: h("mt-order", args.seed, r["id"]))
    with open(args.out, "x", encoding="utf-8", newline="\n") as stream:
        for number, row in enumerate(ordered, 1):
            stream.write(json.dumps({"n": number, **row}, ensure_ascii=False) + "\n")
    cells = Counter((r["tier"], r["vietnam"], r["stub"] in STUBS) for r in ordered)
    print(
        json.dumps(
            {
                "sampled": len(ordered),
                "sha256": file_hash(args.out),
                "cells": {f"tier{t}/vn{int(v)}/stub{int(s)}": c for (t, v, s), c in sorted(cells.items())},
            },
            indent=1,
        )
    )


def run_score(args):
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")
    with open(args.out, "x", encoding="utf-8", newline="\n") as stream:
        for article in read_jsonl(Path(args.scan) / "candidates.jsonl"):
            row = {"id": article["id"], **{k: round(v, 6) for k, v in features(excerpt(article["text"])).items()}}
            stream.write(json.dumps(row) + "\n")
    print(json.dumps({"sha256": file_hash(args.out)}))


def auc(positive, negative):
    """Probability that a random ``mt`` article scores above a random ``clean`` one (ties count half)."""
    if not positive or not negative:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in positive for q in negative)
    return wins / (len(positive) * len(negative))


def wilson(successes, total, z=1.96):
    if total == 0:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(centre - half, 4), round(centre + half, 4)]


def cell_of(row):
    return f"tier{tier_of(row['popularity'])}/vn{int(row['vietnam'])}/stub{int(row['stub'] in STUBS)}"


def run_cells(args):
    """Population size of each sampling cell, in articles and cleaned characters."""
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")
    cells = defaultdict(lambda: {"articles": 0, "chars": 0})
    for row in candidate_index(args.scan, args.popularity).values():
        cell = cells[cell_of(row)]
        cell["articles"] += 1
        cell["chars"] += row["chars"]
    with open(args.out, "x", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(sorted(cells.items())), stream, indent=1)
    print(
        json.dumps(
            {"cells": len(cells), "articles": sum(c["articles"] for c in cells.values()), "sha256": file_hash(args.out)}
        )
    )


FEATURES = (
    "english",
    "no_pronoun",
    "passive_by",
    "bad_spacing",
    "unmarked",
    "ascii_long",
    "sentence_words",
    "capitalized",
)
METADATA = ("foreign", "stub")


def design_row(scores, vietnam, stub):
    return [scores[k] for k in FEATURES] + [float(not vietnam), float(stub in STUBS)]


def fit_logistic(rows, targets, l2=1.0, steps=30):
    """L2-penalised logistic regression on standardised columns, fitted by Newton steps."""
    import numpy as np

    x, y = np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.0
    z = np.c_[np.ones(len(x)), (x - mean) / scale]
    penalty = l2 * np.diag(np.r_[0.0, np.ones(z.shape[1] - 1)])
    weights = np.zeros(z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-z @ weights))
        gradient = z.T @ (p - y) + penalty @ weights
        hessian = (z * (p * (1 - p))[:, None]).T @ z + penalty
        weights -= np.linalg.solve(hessian, gradient)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist()}


def predict(model, rows):
    import numpy as np

    z = (np.asarray(rows, dtype=float) - model["mean"]) / model["scale"]
    return (1 / (1 + np.exp(-(model["weights"][0] + z @ np.asarray(model["weights"][1:]))))).tolist()


def recall_threshold(scores, targets, recall):
    """Highest score cut that flags at least ``recall`` of the positives."""
    positives = sorted((s for s, t in zip(scores, targets) if t), reverse=True)
    return positives[max(math.ceil(recall * len(positives)) - 1, 0)]


def labelled(sample, labels):
    excerpts = {r["id"]: r for r in read_jsonl(sample)}
    rows = []
    for label in read_jsonl(labels):
        article = excerpts[label["id"]]
        rows.append(
            {
                **label,
                "features": features(article["excerpt"]),
                "vietnam": article["vietnam"],
                "stub": article["stub"],
                "popularity": article["popularity"],
            }
        )
    return rows


def weighted_rates(rows, flagged, cells):
    """Population estimates from the stratified sample: each article stands for N_cell / n_cell articles."""
    counts = Counter(cell_of(r) for r in rows)
    result = {}
    for unit in ("articles", "chars"):
        weight = [
            cells[cell_of(r)]["articles"] / counts[cell_of(r)] * (r["chars"] if unit == "chars" else 1) for r in rows
        ]
        total = sum(weight)
        mt = sum(w for w, r in zip(weight, rows) if r["label"] == "mt")
        dropped = sum(w for w, f in zip(weight, flagged) if f)
        kept_mt = sum(w for w, r, f in zip(weight, rows, flagged) if r["label"] == "mt" and not f)
        kept = total - dropped
        result[unit] = {
            "mt_share_before": round(mt / total, 4),
            "dropped_share": round(dropped / total, 4),
            "mt_share_after": round(kept_mt / kept, 4) if kept else None,
            "mt_removed_share": round(1 - kept_mt / mt, 4) if mt else None,
        }
    return result


def rate(successes, total):
    return {
        "k": successes,
        "n": total,
        "rate": round(successes / total, 4) if total else None,
        "ci95": wilson(successes, total),
    }


def run_evaluate(args):
    """Per-feature separation, then a leave-one-out check of a logistic rule at fixed recall targets."""
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")
    rows = [r for r in labelled(args.sample, args.labels) if r["label"] in ("mt", "clean")]
    target = [r["label"] == "mt" for r in rows]
    report = {
        "labels": file_hash(args.labels),
        "sample": file_hash(args.sample),
        "mt": sum(target),
        "clean": len(target) - sum(target),
        "feature_auc": {},
        "feature_auc_foreign": {},
    }
    foreign = [i for i, r in enumerate(rows) if not r["vietnam"]]
    for name in FEATURES:
        values = [r["features"][name] for r in rows]
        report["feature_auc"][name] = round(
            auc([v for v, t in zip(values, target) if t], [v for v, t in zip(values, target) if not t]), 4
        )
        report["feature_auc_foreign"][name] = round(
            auc([values[i] for i in foreign if target[i]], [values[i] for i in foreign if not target[i]]), 4
        )
    matrix = [design_row(r["features"], r["vietnam"], r["stub"]) for r in rows]
    cells = json.loads(Path(args.cells).read_text(encoding="utf-8")) if args.cells else None
    variants = {"features": list(range(len(FEATURES))), "features+metadata": list(range(len(FEATURES) + 2))}
    report["baseline_foreign"] = {
        "recall": rate(sum(t for t, r in zip(target, rows) if not r["vietnam"]), sum(target)),
        "clean_dropped": rate(sum(not t and not r["vietnam"] for t, r in zip(target, rows)), target.count(False)),
    }
    if cells:
        report["baseline_foreign"]["population"] = weighted_rates(rows, [not r["vietnam"] for r in rows], cells)
    report["models"] = {}
    for variant, columns in variants.items():
        select = lambda m: [[row[c] for c in columns] for row in m]
        held_out = [None] * len(rows)
        flags = {recall: [None] * len(rows) for recall in args.recall}
        for i in range(len(rows)):
            train = [j for j in range(len(rows)) if j != i]
            model = fit_logistic(select([matrix[j] for j in train]), [target[j] for j in train], l2=args.l2)
            train_scores = predict(model, select([matrix[j] for j in train]))
            held_out[i] = predict(model, select([matrix[i]]))[0]
            for recall in args.recall:
                cut = recall_threshold(train_scores, [target[j] for j in train], recall)
                flags[recall][i] = held_out[i] >= cut
        entry = {
            "loo_auc": round(
                auc([s for s, t in zip(held_out, target) if t], [s for s, t in zip(held_out, target) if not t]), 4
            ),
            "operating": {},
        }
        for recall in args.recall:
            f = flags[recall]
            tp = sum(a and t for a, t in zip(f, target))
            fp = sum(a and not t for a, t in zip(f, target))
            entry["operating"][str(recall)] = {
                "recall": rate(tp, sum(target)),
                "precision": rate(tp, tp + fp),
                "clean_dropped": rate(fp, target.count(False)),
            }
            if cells:
                entry["operating"][str(recall)]["population"] = weighted_rates(rows, f, cells)
        full = fit_logistic(select(matrix), target, l2=args.l2)
        full_scores = predict(full, select(matrix))
        entry["model"] = {
            **full,
            "columns": [(FEATURES + METADATA)[c] for c in columns],
            "thresholds": {str(r): recall_threshold(full_scores, target, r) for r in args.recall},
        }
        report["models"][variant] = entry
    with open(args.out, "x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=1)
    summary = {
        v: {"loo_auc": e["loo_auc"], **{r: e["operating"][r] for r in e["operating"]}}
        for v, e in report["models"].items()
    }
    print(
        json.dumps(
            {
                "feature_auc": report["feature_auc"],
                "feature_auc_foreign": report["feature_auc_foreign"],
                "baseline_foreign": report["baseline_foreign"],
                "models": summary,
            },
            indent=1,
        )
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample")
    sample.add_argument("--scan", type=Path, required=True)
    sample.add_argument("--popularity", type=Path, required=True)
    sample.add_argument("--count", type=int, default=200)
    sample.add_argument("--seed", default="v4")
    sample.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--scan", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    cells = commands.add_parser("cells")
    cells.add_argument("--scan", type=Path, required=True)
    cells.add_argument("--popularity", type=Path, required=True)
    cells.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--sample", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--cells", type=Path)
    evaluate.add_argument("--recall", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    evaluate.add_argument("--l2", type=float, default=1.0)
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"sample": run_sample, "score": run_score, "cells": run_cells, "evaluate": run_evaluate}[args.command](args)


if __name__ == "__main__":
    main()

"""Set a model's out-of-domain prompt thresholds on its own validation split.

Validation articles are taken in SHA-256 order of their ids (at most
--articles). A model whose validation split is too small can use --val, other
held-out articles, provided none of them is in its training split. Prompts are the first k words of an article's first paragraph and
of one later paragraph, for several k. Articles with an even id hash set the
thresholds (the --quantile of mean prompt NLL in each length bucket); the
others report the false-positive rate. configs/prompt_check_prompts.json holds
prompts written for this check: out-of-domain text (chat, requests, dialogue,
English, code, verse, text without accents) and short encyclopedic prompts as
typed in the demo. The everyday development prompts of
configs/continuation_eval.json and the former demo presets (PROMPT_PRESETS) are
reported as well.

The thresholds file keeps one entry per model, keyed by the weights SHA-256;
running this script replaces only that model's entry.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from inference.engine import InferenceEngine
from inference.prompt_check import BUCKETS, THRESHOLDS, bucket_index, judge, prompt_nll
from train.common import file_hash, write_json

ROOT = Path(__file__).resolve().parents[2]
WORDS = (2, 3, 4, 6, 8, 12, 16, 24, 32)
STATISTIC = "mean NLL of prompt tokens after <bos>, nats per token, trailing spaces removed"
# Prompt presets of the earlier desktop app, kept so the calibration report stays comparable.
PROMPT_PRESETS = {
    'Bách khoa: Hà Nội là…': 'Hà Nội là',
    'Bách khoa: Sông Hồng là…': 'Sông Hồng là con sông',
    'Bách khoa: Hải Phòng là…': 'Hải Phòng là một thành phố',
    'Bách khoa: Sao Thổ là…': 'Sao Thổ là hành tinh',
    'Bách khoa: Nhà Hán là…': 'Nhà Hán là',
    'Bách khoa: Vật lý học là…': 'Vật lý học là',
    'Bách khoa: Phở là…': 'Phở là một món ăn',
    'Tin tức: Theo Sở Y tế…': 'Theo Sở Y tế Hà Nội,',
    'Tin tức: Sáng 2/12, tại TP HCM…': 'Sáng 2/12, tại TP HCM,',
    'Truyện: Ngày xửa ngày xưa…': 'Ngày xửa ngày xưa, có hai anh em',
}


def digest(*parts):
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def article_prompts(article):
    """(kind, words, prompt) from the first paragraph and one later paragraph."""
    paragraphs = [p for p in article["text"].split("\n") if p.split()]
    if not paragraphs:
        return []
    chosen = [("opening", paragraphs[0])]
    if len(paragraphs) > 1:
        chosen.append(("later", paragraphs[1 + int(digest(article["id"], "paragraph"), 16) % (len(paragraphs) - 1)]))
    rows = []
    for kind, paragraph in chosen:
        words = paragraph.split()
        rows += [(kind, k, " ".join(words[:k])) for k in WORDS if len(words) >= k]
    return rows


def upper_quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def read_lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rate(rows):
    return sum(r["out_of_domain"] for r in rows) / len(rows) if rows else None


def calibrate(engine, val_rows, *, quantile, special, context):
    def score(prompt):
        return prompt_nll(
            engine.model, engine.tokenizer, prompt, special_ids=special, device=engine.device, context_length=context
        )

    scored = []
    for article in val_rows:
        half = "calibration" if int(digest(article["id"], "half"), 16) % 2 == 0 else "holdout"
        for kind, words, prompt in article_prompts(article):
            result = score(prompt)
            if result:
                scored.append({"half": half, "kind": kind, "words": words, "prompt": prompt, **result})
    thresholds = []
    for index in range(len(BUCKETS)):
        values = [r["mean_nll"] for r in scored if r["half"] == "calibration" and bucket_index(r["tokens"]) == index]
        if len(values) < 50:
            raise SystemExit(f"Too few calibration prompts in bucket {BUCKETS[index]}: {len(values)}")
        thresholds.append(round(upper_quantile(values, quantile), 4))
    entry = {"quantile": quantile, "thresholds": thresholds}
    judged = [{**r, **judge(r, entry, r["prompt"])} for r in scored]
    return entry, judged, score


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--articles", type=int, default=600)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--val", type=Path, help="held-out articles (JSONL) instead of the model's validation split")
    args = parser.parse_args()
    if args.report.exists():
        raise SystemExit(f"Refusing to overwrite {args.report}")
    if not 0.5 <= args.quantile < 1:
        raise SystemExit("--quantile must be in [0.5, 1)")
    engine = InferenceEngine(args.bundle, use_kv_cache=False)
    split = engine.manifest["split"]["files"]
    if args.val is None:
        val = split["val"]
        if file_hash(ROOT / val["file"]) != val["sha256"]:
            raise SystemExit(f"Validation file does not match the bundle manifest: {val['file']}")
    else:
        val = {"file": args.val.resolve().relative_to(ROOT).as_posix(), "sha256": file_hash(args.val)}
        if file_hash(ROOT / split["train"]["file"]) != split["train"]["sha256"]:
            raise SystemExit(f"Training file does not match the bundle manifest: {split['train']['file']}")
        trained = {json.loads(line)["id"] for line in read_lines(ROOT / split["train"]["file"])}
        if any(json.loads(line)["id"] in trained for line in read_lines(ROOT / val["file"])):
            raise SystemExit("--val holds articles from the model's training split")
    rows = [json.loads(line) for line in read_lines(ROOT / val["file"])]
    rows = sorted(rows, key=lambda r: digest(r["id"], "order"))[: args.articles]
    special = engine.manifest["tokenizer"]["special_token_ids"]
    context = engine.manifest["batch_contract"]["context_length"]
    entry, judged, score = calibrate(engine, rows, quantile=args.quantile, special=special, context=context)

    check = json.loads((ROOT / "configs/prompt_check_prompts.json").read_text(encoding="utf-8"))
    everyday_config = json.loads((ROOT / "configs/continuation_eval.json").read_text(encoding="utf-8"))
    sets = {
        "out_of_domain": [dict(p) for p in check["out_of_domain"]],
        "typed_in_domain": [dict(p) for p in check["in_domain"]],
        "everyday_development": [
            {"id": p["id"], "prompt": p["prompt"]}
            for p in everyday_config["development"] + everyday_config["regression"]
        ],
        "presets": [{"id": name, "prompt": prompt} for name, prompt in PROMPT_PRESETS.items()],
    }
    for rows_ in sets.values():
        for row in rows_:
            row.update(judge(score(row["prompt"]), entry, row["prompt"]))

    holdout = [r for r in judged if r["half"] == "holdout"]
    summary = {
        "holdout_false_positive_rate": rate(holdout),
        "holdout_by_bucket": {
            f"{low}-{high or ''}": rate([r for r in holdout if r["bucket"] == [low, high]]) for low, high in BUCKETS
        },
        "holdout_by_kind": {kind: rate([r for r in holdout if r["kind"] == kind]) for kind in ("opening", "later")},
        "holdout_by_reason": {
            reason: sum(reason in r["reasons"] for r in holdout) / len(holdout)
            for reason in ("surprising", "no_vietnamese_letters")
        },
        **{f"{name}_flag_rate": rate(rows_) for name, rows_ in sets.items()},
        "out_of_domain_by_group": {
            group: f"{sum(r['out_of_domain'] for r in sets['out_of_domain'] if r['group'] == group)}/"
            f"{sum(r['group'] == group for r in sets['out_of_domain'])}"
            for group in sorted({r["group"] for r in sets["out_of_domain"]})
        },
        "flagged_in_domain_or_presets": [
            r["prompt"] for r in sets["typed_in_domain"] + sets["presets"] if r["out_of_domain"]
        ],
    }
    weights = engine.info["files"]["model.pt"]
    stored = {
        "bundle": engine.info["name"],
        "val_file": val["file"],
        "val_sha256": val["sha256"],
        "own_val_split": args.val is None,
        "articles": len(rows),
        "calibration_prompts": sum(r["half"] == "calibration" for r in judged),
        **entry,
        "holdout_false_positive_rate": round(summary["holdout_false_positive_rate"], 4),
        "out_of_domain_flag_rate": round(summary["out_of_domain_flag_rate"], 4),
        "typed_in_domain_flag_rate": round(summary["typed_in_domain_flag_rate"], 4),
    }
    data = (
        json.loads(args.thresholds.read_text(encoding="utf-8"))
        if args.thresholds.is_file()
        else {"statistic": STATISTIC, "buckets": [list(b) for b in BUCKETS], "models": {}}
    )
    data["models"][weights] = stored
    data["models"] = dict(sorted(data["models"].items(), key=lambda item: item[1]["bundle"]))
    args.thresholds.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    write_json(
        args.report,
        {
            "bundle": engine.info["name"],
            "weights_sha256": weights,
            "entry": stored,
            "summary": summary,
            "sets": sets,
            "evaluator_sha256": {
                p: file_hash(ROOT / p)
                for p in ("inference/prompt_check.py", "scripts/analysis/calibrate_prompt_check.py")
            },
            "prompts": judged,
        },
    )
    print(
        json.dumps(
            {"bundle": engine.info["name"], "thresholds": entry["thresholds"], **summary}, ensure_ascii=False, indent=1
        )
    )


if __name__ == "__main__":
    main()

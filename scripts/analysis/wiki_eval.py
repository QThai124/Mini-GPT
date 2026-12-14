"""Encyclopedic evaluation of an inference bundle: fact cloze and continuations.

  cloze     choose among candidate continuations by total log-probability, three ways:
            raw, prior-only (the subject removed) and calibrated (raw minus prior-only)
  generate  continue opening prompts with the demo decoders and run automatic checks
  compare   first minus second report of one task, split and data file, with paired bootstrap intervals
  compare-profiles  two groups of decoding profiles of one generate report, e.g. two temperatures

With --reference, cloze and generate put the opening passage of the subject's
Wikipedia article before each prompt (inference.grounding), as the desktop app
does; prompts whose subject is not found are run without a passage.

Both refuse the test split without --open-test and never overwrite an output.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from evaluate.generation import GenerationConfig
from evaluate.wiki_eval import (
    calibrated_scores,
    choice_logprobs,
    compare_profiles,
    compare_reports,
    continuation_checks,
    greedy_answer,
    passage_details,
    score_item,
    summarize_cloze,
    summarize_continuations,
)
from inference.engine import InferenceEngine
from inference.grounding import Grounding
from train.common import file_hash, write_json


def custom_profiles(path, context_length):
    """Decoding settings to compare, from a JSON file {name: GenerationConfig fields}; the length limit,
    context, trailing-space healing and sentence stop stay those of the standard profiles."""
    fixed = {
        "max_new_tokens": 48,
        "context_length": context_length,
        "heal_trailing_space": True,
        "stop_at_sentence_end": True,
    }
    named = json.loads(Path(path).read_text(encoding="utf-8"))
    if any(set(fields) & set(fixed) for fields in named.values()):
        raise SystemExit(f"Profiles may not change {sorted(fixed)}")
    return {name: GenerationConfig(**{**fields, **fixed}) for name, fields in named.items()}


def profiles(context_length):
    """The demo's "Greedy" and "Ít lặp, UTF-8 hợp lệ" settings, stopping at the end of a sentence."""
    greedy = GenerationConfig(
        max_new_tokens=48,
        greedy=True,
        temperature=0.8,
        context_length=context_length,
        heal_trailing_space=True,
        stop_at_sentence_end=True,
    )
    sampled = GenerationConfig(
        max_new_tokens=48,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        valid_utf8=True,
        context_length=context_length,
        heal_trailing_space=True,
        stop_at_sentence_end=True,
    )
    return {
        "greedy": greedy,
        "seed42": GenerationConfig(**{**asdict(sampled), "seed": 42}),
        "seed43": GenerationConfig(**{**asdict(sampled), "seed": 43}),
    }


def load_rows(path, split, open_test):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if split == "test" and not open_test:
        raise SystemExit("The test split needs --open-test (open it once, after the model is locked).")
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise SystemExit(f"No rows for split {split!r} in {path}")
    return selected


def select_subset(rows, path, key):
    """Rows whose id is listed under ``key`` in the JSON file ``path``, in the order of ``rows``."""
    ids = json.loads(Path(path).read_text(encoding="utf-8"))[key]
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise SystemExit(f"{key!r} in {path} must be a list of distinct ids")
    missing = set(ids) - {row["id"] for row in rows}
    if missing:
        raise SystemExit(f"{len(missing)} ids of {key!r} are not rows of this split")
    chosen = set(ids)
    return (
        [row for row in rows if row["id"] in chosen],
        {"file": Path(path).as_posix(), "sha256": file_hash(path), "key": key, "rows": len(ids)},
    )


def header(args, engine, path):
    grounding = getattr(args, "grounding", None)
    return {
        "bundle": engine.info["name"],
        "weights_sha256": engine.info["files"]["model.pt"],
        "tokenizer_sha256": engine.info["files"]["tokenizer.json"],
        "data": Path(path).as_posix(),
        "data_sha256": file_hash(path),
        "split": args.split,
        "limit": args.limit,
        "evaluator_sha256": {
            p: file_hash(Path(__file__).resolve().parents[2] / p)
            for p in ("evaluate/wiki_eval.py", "scripts/analysis/wiki_eval.py", "evaluate/generation.py")
        },
        **(
            {
                "grounding": {
                    **grounding.info,
                    "code_sha256": {
                        p: file_hash(Path(__file__).resolve().parents[2] / p)
                        for p in ("inference/grounding.py", "inference/retrieval.py")
                    },
                }
            }
            if grounding
            else {}
        ),
    }


SCORINGS = ("raw", "prior_only", "calibrated")


def run_cloze(args, engine):
    grounding = getattr(args, "grounding", None)
    items = load_rows(args.items, args.split, args.open_test)[: args.limit]
    if any(len(item["candidates"]) < 2 for item in items):
        raise SystemExit("Every item needs at least two candidates")
    special = engine.manifest["tokenizer"]["special_token_ids"]

    def scores_for(prompt, candidates):
        return choice_logprobs(
            engine.model, engine.tokenizer, prompt, candidates, special_ids=special, device=engine.device
        )

    context = engine.manifest["batch_contract"]["context_length"]
    results = {name: [] for name in SCORINGS}
    sources = []
    for item in items:
        passage, source = "", None
        if grounding:
            longest = max(
                len(engine.tokenizer.encode(item[key] + candidate, add_special_tokens=False).ids)
                for key in ("prompt", "prior_prompt")
                for candidate in item["candidates"]
            )
            passage, source = grounding.context(item["prompt"], engine.tokenizer, context - 1 - longest)
            passage = passage or ""
            sources.append(
                {
                    "id": item["id"],
                    "source": source and {k: v for k, v in source.items() if k != "passage"},
                    "source_article": bool(source) and source["article_id"] == item["source"]["article_id"],
                    "answer_in_passage": bool(source) and item["answer"].strip() in source["passage"],
                }
            )
        raw = scores_for(passage + item["prompt"], item["candidates"])
        prior = scores_for(passage + item["prior_prompt"], item["candidates"])
        for name, scores in zip(SCORINGS, (raw, prior, calibrated_scores(raw, prior))):
            best = max(range(len(scores)), key=lambda i: scores[i]["logprob"])
            results[name].append(
                {**score_item(item, scores), "answer": item["answer"], "chosen": item["candidates"][best]}
            )
        # Greedy reads the subject, so it belongs with the raw scoring only.
        results["raw"][-1].update(
            greedy_answer(
                engine.model,
                engine.tokenizer,
                passage + item["prompt"],
                item["answer"],
                special_ids=special,
                device=engine.device,
                context_length=context,
            )
        )
    return {
        **header(args, engine, args.items),
        "task": "cloze",
        "scorings": {
            "raw": "log P(candidate | prompt); greedy_top1: plain greedy decoding writes the gold answer",
            "prior_only": "log P(candidate | prior_prompt), the subject removed",
            "calibrated": "raw - prior_only; ties count against the gold answer",
        },
        "summary": {name: summarize_cloze(results[name]) for name in SCORINGS},
        "items": [
            {k: item.get(k) for k in ("id", "relation", "block", "prompt", "prior_prompt", "candidates", "answer")}
            for item in items
        ],
        "results": results,
        **({"sources": sources} if grounding else {}),
    }


def run_generate(args, engine):
    grounding = getattr(args, "grounding", None)
    prompts = load_rows(args.prompts, args.split, args.open_test)
    subset = None
    if args.subset:
        prompts, subset = select_subset(prompts, *args.subset)
    prompts = prompts[: args.limit]
    context = engine.manifest["batch_contract"]["context_length"]
    chosen = custom_profiles(args.profiles, context) if args.profiles else profiles(context)
    outputs = []
    for name, config in chosen.items():
        for row in prompts:
            if grounding:
                result = grounding.complete(engine, row["prompt"], config)
                source = result["grounding"]["source"]
                extra = {
                    "source": source and {k: v for k, v in source.items() if k != "passage"},
                    "source_article": bool(source) and source["article_id"] == row["source"]["article_id"],
                    "context_tokens": result.get("context_tokens", 0),
                    **{key: result[key] for key in ("number_bans", "claim_bans") if key in result},
                    **passage_details(result["continuation"], source and source["passage"], row["prompt"]),
                }
            else:
                result, extra = engine.complete(row["prompt"], config), {}
            outputs.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "profile": name,
                    "prompt": row["prompt"],
                    "continuation": result["continuation"],
                    "stop": result["stop"],
                    "new_token_ids": result["new_token_ids"],
                    **extra,
                    **continuation_checks(row["prompt"], result["continuation"], row["group"], row.get("kind")),
                }
            )
    summary = {name: summarize_continuations([o for o in outputs if o["profile"] == name]) for name in chosen}
    summary["all"] = summarize_continuations(outputs)
    return {
        **header(args, engine, args.prompts),
        "task": "generate",
        "subset": subset,
        "profiles": {k: asdict(v) for k, v in chosen.items()},
        "summary": summary,
        "outputs": outputs,
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="task", required=True)
    for name in ("cloze", "generate"):
        p = sub.add_parser(name)
        p.add_argument("--bundle", type=Path, required=True)
        p.add_argument("--items" if name == "cloze" else "--prompts", type=Path, required=True)
        p.add_argument("--split", choices=("dev", "test"), required=True)
        p.add_argument("--open-test", action="store_true")
        p.add_argument("--limit", type=int, help="First N rows only, for a mechanism check")
        p.add_argument("--device", default="cpu")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--reference", type=Path, help="reference index: put the subject's Wikipedia passage first")
        p.add_argument("--strip-parentheses", action="store_true", help="drop parenthesized asides of the passage")
        if name == "generate":
            p.add_argument("--profiles", type=Path, help="JSON {name: decoding fields} instead of the demo profiles")
            p.add_argument(
                "--subset",
                nargs=2,
                metavar=("FILE", "KEY"),
                help="Only the prompt ids listed under KEY in a JSON file, e.g. one half of a test set",
            )
    p = sub.add_parser("compare")
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--second", type=Path, required=True)
    p.add_argument("--scoring", choices=SCORINGS, default="raw")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("compare-profiles")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--first", nargs="+", required=True, help="Profile names, e.g. the seeds of one setting")
    p.add_argument("--second", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    if args.task == "compare-profiles":
        report = compare_profiles(json.loads(args.report.read_text(encoding="utf-8")), args.first, args.second)
        write_json(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return
    if args.task == "compare":
        read = lambda path: json.loads(path.read_text(encoding="utf-8"))
        report = compare_reports(read(args.first), read(args.second), scoring=args.scoring)
        write_json(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return
    engine = InferenceEngine(args.bundle, device=args.device)
    if args.strip_parentheses and not args.reference:
        raise SystemExit("--strip-parentheses needs --reference")
    args.grounding = Grounding(args.reference, clean=args.strip_parentheses) if args.reference else None
    report = run_cloze(args, engine) if args.task == "cloze" else run_generate(args, engine)
    write_json(args.output, report)
    summary = report["summary"]
    if args.task == "cloze":
        summary = {name: s["all"] for name, s in summary.items()}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

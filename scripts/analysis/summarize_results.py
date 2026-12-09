"""Export comparable evaluation results; reject mixed datasets and smoke runs."""

import argparse
import csv
import math
from pathlib import Path

from train.common import read_json


def comparable_rows(paths, *, allow_smoke=False):
    rows, reference = [], None
    for path in paths:
        result = read_json(path)
        if not allow_smoke and result.get("purpose", "experiment") != "experiment":
            raise ValueError(f"Not a final experiment result: {path}")
        signature = {key: result[key] for key in (
            "data_version", "manifest_sha256", "tokenizer_sha256", "split_sha256",
            "context_length", "split", "n_scored_tokens",
        )}
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError(f"Results use different data, tokenizer, context or scored targets: {path}")
        count, nll = result["n_scored_tokens"], result["mean_nll"]
        if count <= 0 or not math.isfinite(nll) or nll > 700:
            raise ValueError(f"Invalid token count or NLL: {path}")
        if (not math.isclose(result["sum_nll"] / count, nll, rel_tol=1e-8)
                or not math.isclose(math.exp(nll), result["perplexity"], rel_tol=1e-8)):
            raise ValueError(f"Inconsistent NLL/perplexity: {path}")
        rows.append({"result_file": str(path), "model": result["model"],
                     "parameters": result.get("parameters", ""), "seed": result["seed"],
                     "step": result.get("step", ""), "split": result["split"],
                     "n_scored_tokens": count, "mean_nll": nll,
                     "perplexity": result["perplexity"], "data_version": result["data_version"],
                     "purpose": result.get("purpose", "experiment"),
                     "manifest_sha256": result["manifest_sha256"],
                     "checkpoint_or_model_sha256": result.get("checkpoint_sha256", result.get("model_sha256", ""))})
    if not rows:
        raise ValueError("Supply at least one evaluation result")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-smoke", action="store_true", help="For pipeline checks only, never the final comparison")
    args = parser.parse_args()
    rows = comparable_rows(args.results, allow_smoke=args.allow_smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} comparable results to {args.output}")


if __name__ == "__main__":
    main()

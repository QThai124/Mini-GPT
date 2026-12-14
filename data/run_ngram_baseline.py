"""Fit on train, select smoothing on validation, then score the frozen test split."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from .next_token_dataset import NextTokenDataset
from .next_token_loader import build_dataloader
from .ngram_baseline import NGram, count_pairs
from .vi_tokenizer import load_text_tokenizer

ALPHA = 0.1
K_VALUES = (1, 5, 20)
SEED = 42
BATCH_SIZE = 64
MAX_NEW_TOKENS = 48
PROMPTS = ("Hà Nội là", "Tiếng Việt có", "Trong lịch sử Việt Nam,", "Sáng nay ở ga tàu,")


def check_toy_model():
    observed = Counter({(0, 1): 2, (1, 2): 1})
    model = NGram(4, ALPHA, 5, observed)
    assert model.histories == {0: 2, 1: 1} and model.unigrams == {1: 2, 2: 1}
    assert math.isclose(model.probability(0, 1), (2 + 5 * (2.1 / 3.4)) / 7)
    assert math.isclose(model.probability(3, 2), 1.1 / 3.4)
    assert model.probability(3, 0) > 0
    assert all(math.isclose(sum(model.probability(x, y) for y in range(4)), 1) for x in range(4))
    nll = model.score(observed)["sum_nll"]
    assert math.isclose(nll, -2 * math.log(model.probability(0, 1)) - math.log(model.probability(1, 2)))
    return {
        "history_counts": dict(model.histories),
        "unigram_counts": dict(model.unigrams),
        "p_1_given_0": model.probability(0, 1),
        "p_2_given_unseen_3": model.probability(3, 2),
        "p_0_given_unseen_3": model.probability(3, 0),
        "probability_sums": "pass",
    }


def read_counts(split, root, manifest_path="outputs/ngay-2/manifest-v1.json"):
    dataset = NextTokenDataset(split, root, manifest_path=manifest_path)
    loader = build_dataloader(dataset, batch_size=BATCH_SIZE, seed=SEED)
    counts = count_pairs(loader, dataset.ignore_index)
    eos, pad = (dataset.special_token_ids[key] for key in ("<eos>", "<pad>"))
    if (
        counts.total() != dataset.target_count
        or any(x == pad or y == pad for x, y in counts)
        or sum(n for (_, y), n in counts.items() if y == eos) != dataset.article_count
    ):
        raise ValueError(f"Invalid scored positions in {split}")
    return counts


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/ngay-2/manifest-v1.json"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        '--validation-only',
        action='store_true',
        help='Fit and select smoothing on validation; do not access test or generate samples',
    )
    args = parser.parse_args()
    root = args.project_root
    manifest_bytes = (root / args.manifest).read_bytes()
    manifest = json.loads(manifest_bytes)
    if args.output_dir is None:
        if manifest["version"] != "v1":
            parser.error("Use --output-dir for a new data version to preserve the v1 baseline")
        args.output_dir = Path("outputs/ngram-v1")
    out = args.output_dir
    if args.validation_only and out.exists():
        raise FileExistsError('Use a new output directory for validation-only evidence')
    out.mkdir(parents=True, exist_ok=True)
    config = manifest["tokenizer"]
    provenance = {
        "data_version": manifest["version"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "tokenizer_sha256": config["sha256"],
        "split_sha256": {name: entry["sha256"] for name, entry in manifest["split"]["files"].items()},
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "context_length": manifest["batch_contract"]["context_length"],
    }
    toy = check_toy_model()
    start = perf_counter()
    train = read_counts("train", root, args.manifest)
    train_seconds = perf_counter() - start
    print(f"Train: {train.total():,} targets, {len(train):,} distinct pairs", flush=True)
    val = read_counts("val", root, args.manifest)
    candidates = []
    for k in K_VALUES:
        model = NGram(config["vocab_size"], ALPHA, k, train)
        candidates.append({"k": k, **model.score(val)})
    chosen = min(candidates, key=lambda result: result["mean_nll"])["k"]
    model = NGram(config["vocab_size"], ALPHA, chosen, train)
    validation = {
        "selection_split": "val",
        "alpha": ALPHA,
        "k_selected": chosen,
        "unigram": model.score(val, order=1),
        "bigram_candidates": candidates,
    }
    write_json(out / "validation.json", validation)
    model_path = out / "bigram.json.gz"
    model.save(model_path, provenance)
    reloaded, saved_provenance = NGram.load(model_path)
    if saved_provenance != provenance or reloaded.score(val) != model.score(val):
        raise ValueError("Reloaded model differs from selected model")
    print(f"Selected k={chosen} on validation and saved model", flush=True)
    if args.validation_only:
        write_json(
            out / 'selection-provenance.json',
            {
                **provenance,
                'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                'scope': 'Train fit and validation-only smoothing selection; no test scoring or generation.',
                'train_scored_targets': train.total(),
                'distinct_train_pairs': len(train),
            },
        )
        return

    start = perf_counter()
    test = read_counts("test", root, args.manifest)
    metrics = reloaded.score(test)
    result = {
        "model": "interpolated bigram",
        "order": 2,
        "split": "test",
        "alpha": ALPHA,
        "k": chosen,
        **provenance,
        **metrics,
        "train_scored_targets": train.total(),
        "distinct_train_pairs": len(train),
        "train_count_seconds": train_seconds,
        "test_seconds": perf_counter() - start,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "toy_checks": toy,
    }
    write_json(out / "test.json", result)
    tokenizer = load_text_tokenizer(root / config["file"], expected_sha256=config["sha256"])
    examples = [
        reloaded.generate(
            tokenizer, prompt, special_ids=config["special_token_ids"], seed=SEED + i, max_new_tokens=MAX_NEW_TOKENS
        )
        for i, prompt in enumerate(PROMPTS)
    ]
    write_json(
        out / "generation.json",
        {
            "sampling": "categorical",
            "max_new_tokens": MAX_NEW_TOKENS,
            "prompt_status": "proposed_for_B_and_C",
            "examples": examples,
        },
    )
    print(
        f"Test: {metrics['n_scored_tokens']:,} targets, NLL {metrics['mean_nll']:.6f}, PPL {metrics['perplexity']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

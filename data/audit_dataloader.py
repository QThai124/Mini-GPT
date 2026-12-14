"""Reconcile every padded batch against adjacent token pairs in the original articles."""

import argparse
from array import array
from collections import Counter
import json
from pathlib import Path

import torch

from .next_token_dataset import NextTokenDataset
from .next_token_loader import build_dataloader
from .vi_tokenizer import load_text_tokenizer


def window_key(inputs, targets):
    return array("I", inputs + targets).tobytes()


def audit_split(name, root, split, tokenizer, batch_size, manifest_path="outputs/ngay-2/manifest-v1.json"):
    dataset = NextTokenDataset(name, root, manifest_path=manifest_path)
    bos, eos, pad = (dataset.special_token_ids[key] for key in ("<bos>", "<eos>", "<pad>"))
    context, ignore = dataset.context_length, dataset.ignore_index
    expected = []
    for line in (root / split["file"]).read_bytes().splitlines():
        article = json.loads(line)
        tokens = [bos, *tokenizer.encode(article["text"], add_special_tokens=False).ids, eos]
        for start in range(0, len(tokens) - 1, context):
            end = min(start + context, len(tokens) - 1)
            expected.append(window_key(tokens[start:end], tokens[start + 1 : end + 1]))
    outstanding = Counter(expected)
    rows = scored = eos_count = padding = 0
    for batch in build_dataloader(dataset, batch_size=batch_size, seed=42):
        inputs, targets = batch["input_ids"], batch["targets"]
        assert inputs.shape == targets.shape and inputs.shape[1] == context
        assert inputs.dtype == targets.dtype == torch.long
        for x, y in zip(inputs.tolist(), targets.tolist()):
            valid = sum(target != ignore for target in y)
            assert valid > 0 and ignore not in y[:valid] and pad not in x[:valid]
            assert y[valid:] == [ignore] * (context - valid) and x[valid:] == [pad] * (context - valid)
            key = window_key(x[:valid], y[:valid])
            assert outstanding[key] > 0, f"Unexpected or repeated window in {name}"
            outstanding[key] -= 1
            if name != "train":
                assert key == expected[rows], f"Evaluation order differs in {name}"
            rows += 1
            scored += valid
            eos_count += y[:valid].count(eos)
            padding += context - valid
    assert not any(outstanding.values())
    assert rows == len(expected) == len(dataset)
    assert scored == split["expected_targets_with_eos"]
    assert eos_count == split["articles"]
    return {"windows": rows, "scored_targets": scored, "eos_targets": eos_count, "ignored_padding": padding}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/ngay-2/manifest-v1.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root
    manifest = json.loads((root / args.manifest).read_text(encoding="utf-8"))
    if args.output is None:
        if manifest["version"] != "v1":
            parser.error("Use --output for a new data version to preserve the v1 audit")
        args.output = Path("outputs/ngay-3/doi-chieu-target.json")
    config = manifest["tokenizer"]
    tokenizer = load_text_tokenizer(root / config["file"], expected_sha256=config["sha256"])
    batch_size = 64
    results = {}
    for name, split in manifest["split"]["files"].items():
        results[name] = audit_split(name, root, split, tokenizer, batch_size, args.manifest)
        print(name, results[name], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"data_version": manifest["version"], "batch_size": batch_size, "seed": 42, "splits": results}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

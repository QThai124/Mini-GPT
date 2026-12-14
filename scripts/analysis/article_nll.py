"""Score a model bundle per article on manifest splits, or compare two such reports.

``score`` uses the runtime of ``scripts.analysis.heldout_nll`` (FP32, manual attention,
TF32 off) and writes the NLL of every article. ``compare`` gives the paired
bootstrap of the mean NLL difference per split and pooled. Both are
diagnostics, not gates.

    python -m scripts.analysis.article_nll score --bundle artifacts/models/gpt-quality-v3 \
        --manifest runs/.../manifest-256.json --splits core_person core_city --output v3-256.json
    python -m scripts.analysis.article_nll compare --first v3-256.json --second 6x512-256.json --output cmp.json
"""

import argparse
import json
from pathlib import Path
import platform
import time

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from evaluate.article_nll import article_sums, compare, split_record, window_articles
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json


def score(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    began = time.time()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = args.bundle / "model.pt"
    saved = load_checkpoint(weights)
    manifest = read_json(args.manifest)
    if saved["provenance"].get("tokenizer_sha256") != manifest["tokenizer"]["sha256"]:
        raise ValueError("Checkpoint tokenizer differs from the manifest")
    config = dict(saved["model_config"])
    if manifest["batch_contract"]["context_length"] > config["context_length"]:
        raise ValueError("The manifest context is longer than the model's")
    if config.get("model_type", "gpt") == "gpt":
        config["attention_backend"] = "manual"
    model = create_model(config)
    model.load_state_dict(saved["model"], strict=True)
    metrics = {}
    for split in args.splits:
        data = NextTokenDataset(split, ".", manifest_path=args.manifest.as_posix())
        owner = window_articles(data.article_lengths, data.context_length)
        if len(owner) != len(data):
            raise ValueError("Window bookkeeping differs from the dataset")
        file = manifest["split"]["files"][split]["file"]
        with open(file, encoding="utf-8") as stream:
            ids = [json.loads(line)["id"] for line in stream]
        sums, counts = article_sums(
            model, build_dataloader(data, batch_size=args.batch_size), owner, data.article_count
        )
        if sum(counts) != data.target_count:
            raise ValueError(f"Scored {sum(counts)} targets; manifest requires {data.target_count}")
        metrics[split] = split_record(ids, sums, counts)
    bundle = read_json(args.bundle / "bundle.json")
    write_json(
        args.output,
        dict(
            schema="article-nll-v1",
            model=bundle.get("name", args.bundle.name),
            bundle=args.bundle.as_posix(),
            weights_sha256=file_hash(weights),
            manifest=args.manifest.as_posix(),
            manifest_sha256=file_hash(args.manifest),
            context_length=manifest["batch_contract"]["context_length"],
            metrics=metrics,
            precision="fp32",
            tf32=False,
            attention_backend=config.get("attention_backend"),
            torch=torch.__version__,
            python=platform.python_version(),
            seconds=round(time.time() - began, 1),
        ),
    )
    print({split: round(record["mean_nll"], 4) for split, record in metrics.items()})


def compare_reports(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    first, second = read_json(args.first), read_json(args.second)
    if first["manifest_sha256"] != second["manifest_sha256"]:
        raise ValueError("Reports use different manifests")
    result = compare(first, second, resamples=args.resamples, seed=args.seed)
    result["inputs"] = {
        "first": args.first.as_posix(),
        "second": args.second.as_posix(),
        "manifest_sha256": first["manifest_sha256"],
    }
    write_json(args.output, result)
    print(
        {split: (round(r["difference"], 4), r["verdict"]) for split, r in result["by_split"].items()},
        "pooled",
        round(result["pooled"]["difference"], 4),
        result["pooled"]["verdict"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("score")
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--manifest", type=Path, required=True, help="path relative to the source root")
    s.add_argument("--splits", nargs="+", required=True)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--output", type=Path, required=True)
    c = commands.add_parser("compare")
    c.add_argument("--first", type=Path, required=True)
    c.add_argument("--second", type=Path, required=True)
    c.add_argument("--resamples", type=int, default=10000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (score if args.command == "score" else compare_reports)(args)


if __name__ == "__main__":
    main()

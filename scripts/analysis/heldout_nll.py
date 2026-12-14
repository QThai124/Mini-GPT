"""Score one checkpoint on manifest splits with the paired-run evaluator.

Runtime matches the paired collection step: FP32 weights, manual attention
for GPT models, TF32 disabled, document-local windows from the selected
manifest. Training checkpoints and inference bundles (without training
state) are both accepted. The output is a diagnostic record; it does not
select checkpoints and is not a gate unless the locked design names the split
as one.
"""

import argparse
from pathlib import Path
import platform
import time

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from evaluate.metrics import evaluate
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json
from train.runtime import prepare_cuda_environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--manifest", type=Path, required=True, help="Path relative to the source root")
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--splits", nargs="+", required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if file_hash(a.checkpoint) != a.checkpoint_sha256:
        raise ValueError("Checkpoint checksum differs")
    if file_hash(a.manifest) != a.manifest_sha256:
        raise ValueError("Manifest checksum differs")
    if a.device == "cuda":
        prepare_cuda_environment()
    began = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = load_checkpoint(a.checkpoint)
    manifest = read_json(a.manifest)
    if saved["provenance"].get("tokenizer_sha256") != manifest["tokenizer"]["sha256"]:
        raise ValueError("Checkpoint tokenizer differs from the manifest")
    config = dict(saved["model_config"])
    if config.get("model_type", "gpt") == "gpt":
        config["attention_backend"] = "manual"
    model = create_model(config).to(a.device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    metrics = {}
    for split in a.splits:
        data = NextTokenDataset(split, ".", manifest_path=a.manifest.as_posix(), token_cache_directory=a.cache)
        result = evaluate(
            model, build_dataloader(data, batch_size=32), device=a.device, expected_targets=data.target_count
        )
        metrics[split] = {**result, "articles": data.article_count, "targets": data.target_count}
    write_json(
        a.output,
        dict(
            schema="checkpoint-split-nll-v1",
            checkpoint=a.checkpoint.as_posix(),
            checkpoint_sha256=a.checkpoint_sha256,
            step=saved.get("state", {}).get("step"),
            tokens_seen=saved.get("state", {}).get("tokens_seen"),
            manifest=a.manifest.as_posix(),
            manifest_sha256=a.manifest_sha256,
            metrics=metrics,
            device=a.device,
            attention_backend=config.get("attention_backend"),
            precision="fp32",
            tf32=False,
            torch=torch.__version__,
            python=platform.python_version(),
            seconds=round(time.time() - began, 1),
        ),
    )
    print({k: round(v["mean_nll"], 6) for k, v in metrics.items()})


if __name__ == "__main__":
    main()

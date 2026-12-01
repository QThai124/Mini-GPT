"""Evaluate one saved checkpoint on a verified split without changing its weights."""

import argparse
from pathlib import Path

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from evaluate.metrics import evaluate
from train.checkpoint import load_checkpoint
from train.common import create_model, data_provenance, file_hash, resolve_device, write_json


def verified_checkpoint(path, root, manifest_path, device):
    saved = load_checkpoint(path)
    actual = data_provenance(root, manifest_path)
    for key in ("data_version", "manifest_sha256", "tokenizer_sha256", "split_sha256", "context_length"):
        if saved["provenance"][key] != actual[key]:
            raise ValueError(f"Checkpoint/data mismatch: {key}")
    model = create_model(saved["model_config"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = resolve_device(args.device)
    model, saved = verified_checkpoint(args.checkpoint, Path.cwd(), args.manifest, device)
    dataset = NextTokenDataset(args.split, manifest_path=args.manifest)
    scores = evaluate(model, build_dataloader(dataset, args.batch_size), device=device,
                      expected_targets=dataset.target_count)
    result = {"model": saved["model_config"]["model_type"], "model_config": saved["model_config"],
              "parameters": sum(p.numel() for p in model.parameters()), "split": args.split,
              "checkpoint_sha256": file_hash(args.checkpoint), "step": saved["state"]["step"],
              "seed": saved["train_config"]["seed"], **saved["provenance"], **scores}
    write_json(args.output, result)
    print(f"{args.split}: {scores['n_scored_tokens']} targets; PPL {scores['perplexity']:.6f}")


if __name__ == "__main__":
    main()

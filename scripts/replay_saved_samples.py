"""Regenerate saved continuation samples and compare token IDs exactly.

Each saved row carries its prompt and the decoder configuration it was made
with. Rows are regenerated with the same checkpoint, decoder settings and
runtime family (manual attention, FP32, TF32 disabled) and compared token by
token. A mismatch is reported with its first differing position; nothing is
rescored or replaced.
"""
import argparse
from pathlib import Path
import platform
import time

import torch

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, write_json
from train.runtime import prepare_cuda_environment


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return None if len(left) == len(right) else min(len(left), len(right))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--samples-sha256", required=True)
    p.add_argument("--manifest", type=Path, default=Path("outputs/continuation-news-augmentation-v2/augmented-manifest.json"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if file_hash(a.checkpoint) != a.checkpoint_sha256 or file_hash(a.samples) != a.samples_sha256:
        raise ValueError("Input checksum differs")
    if a.device == "cuda":
        prepare_cuda_environment()
    began = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = load_checkpoint(a.checkpoint)
    model = create_model({**saved["model_config"], "attention_backend": "manual"}).to(a.device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    manifest = read_json(a.manifest)
    tokenizer = load_text_tokenizer(manifest["tokenizer"]["file"], expected_sha256=manifest["tokenizer"]["sha256"])
    special = manifest["tokenizer"]["special_token_ids"]
    rows = []
    for item in read_json(a.samples):
        config = GenerationConfig(**item["config"])
        result = generate(model, tokenizer, item["prompt"], config, special_ids=special, device=a.device)
        position = first_difference(item["new_token_ids"], result["new_token_ids"])
        rows.append(dict(id=item.get("id"), identical=position is None and result["continuation"] == item["continuation"],
                         first_differing_token=position, saved_tokens=len(item["new_token_ids"]),
                         regenerated_tokens=len(result["new_token_ids"]), saved_stop=item.get("stop"),
                         regenerated_stop=result["stop"], regenerated_continuation=result["continuation"]))
    gpu = torch.cuda.get_device_name() if a.device == "cuda" else None
    write_json(a.output, dict(
        schema="saved-sample-replay-v1", checkpoint=a.checkpoint.as_posix(), checkpoint_sha256=a.checkpoint_sha256,
        samples=a.samples.as_posix(), samples_sha256=a.samples_sha256,
        generation_module_sha256=file_hash("evaluate/generation.py"), device=a.device, gpu=gpu,
        attention_backend="manual", precision="fp32", tf32=False, torch=torch.__version__,
        cuda=torch.version.cuda, python=platform.python_version(), prompts=len(rows),
        identical=sum(r["identical"] for r in rows), rows=rows, seconds=round(time.time() - began, 1)))
    print({"prompts": len(rows), "identical": sum(r["identical"] for r in rows)})


if __name__ == "__main__":
    main()

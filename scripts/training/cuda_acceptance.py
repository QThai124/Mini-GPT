"""Real-data CUDA smoke/resume checks, isolated from published benchmark runs."""

import json
from pathlib import Path
import subprocess
import sys

import torch

from train.common import write_json


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def main():
    output = Path("runs/release-cuda-acceptance")
    output.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    results = {}
    for name in ("lstm", "gpt_small", "gpt_medium", "gpt_large"):
        config = json.loads(Path(f"configs/experiments/{name}_v2.json").read_text())
        config["purpose"] = "smoke_release_acceptance_not_benchmark"
        config["train"].update(
            max_steps=20,
            eval_every=20,
            checkpoint_every=8,
            cudnn_enabled=name != "lstm",
            deterministic=True,
            allow_tf32=False,
        )
        config_path = output / f"{name}.json"
        write_json(config_path, config)
        for kind, stop, resume in (("continuous", 20, False), ("resumed", 8, False), ("resumed", 20, True)):
            run = output / f"{name}-{kind}"
            command = [
                sys.executable,
                "-m",
                "scripts.train",
                "--config",
                str(config_path),
                "--run-dir",
                str(run),
                "--stop-after-steps",
                str(stop),
            ]
            if resume:
                command += ["--resume", str(run / "last.pt")]
            with (output / f"{name}-{kind}-{stop}.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        folders = [output / f"{name}-{kind}" for kind in ("continuous", "resumed")]
        a, b = [torch.load(p / "last.pt", map_location="cpu", weights_only=False) for p in folders]
        events = [[json.loads(x) for x in (p / "metrics.jsonl").read_text().splitlines()] for p in folders]
        result = {
            "model_bitwise_equal": equal(a["model"], b["model"]),
            "optimizer_bitwise_equal": equal(a["optimizer"], b["optimizer"]),
            "train_metrics_equal": [x["train"] for x in events[0]] == [x["train"] for x in events[1]],
            "validation_equal": events[0][-1]["validation"] == events[1][-1]["validation"],
            "runtime": a["runtime"],
            "format_version": a["format_version"],
            "steps": a["state"]["step"],
            "source": a["provenance"],
        }
        assert all(
            result[k]
            for k in ("model_bitwise_equal", "optimizer_bitwise_equal", "train_metrics_equal", "validation_equal")
        ), result
        results[name] = result
        write_json(output / "results.json", results)
        print(name, "passed", flush=True)
        del a, b


if __name__ == "__main__":
    main()

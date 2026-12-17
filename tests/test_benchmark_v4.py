import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts.analysis import benchmark_v4 as bench

MODELS = {
    "lstm": {
        "model_type": "lstm",
        "vocab_size": 32,
        "embedding_dim": 4,
        "hidden_size": 4,
        "num_layers": 1,
        "dropout": 0.0,
        "pad_token_id": 2,
    },
    "gpt-s": {
        "model_type": "gpt",
        "vocab_size": 32,
        "context_length": 8,
        "n_layer": 1,
        "n_head": 1,
        "n_embd": 4,
        "dropout": 0.0,
        "pad_token_id": 2,
    },
    "gpt-m": {
        "model_type": "gpt",
        "vocab_size": 32,
        "context_length": 8,
        "n_layer": 2,
        "n_head": 1,
        "n_embd": 4,
        "dropout": 0.0,
        "pad_token_id": 2,
    },
    "gpt-l": {
        "model_type": "gpt",
        "vocab_size": 32,
        "context_length": 8,
        "n_layer": 3,
        "n_head": 1,
        "n_embd": 4,
        "dropout": 0.0,
        "pad_token_id": 2,
    },
}
PROVENANCE = {"manifest_sha256": "m", "tokenizer_sha256": "t", "split_sha256": {"train": "a"}, "context_length": 8}


def metric(nll, targets):
    return {"sum_nll": nll * targets, "n_scored_tokens": targets, "mean_nll": nll, "perplexity": math.exp(nll)}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_run(folder, arch, seed, steps, offset):
    """A run of ``steps`` updates, 3 targets each, scored every 2 updates and at the end."""
    lines, tokens = [], 0
    for step in range(1, steps + 1):
        tokens += 3
        row = {"step": step, "tokens_seen": tokens, "learning_rate": 0.001, "train": metric(5.0, 3)}
        if step % 2 == 0 or step == steps:
            row["validation"] = metric(4.0 + offset - step / 100, 10)
        lines.append(json.dumps(row))
    folder.mkdir(parents=True)
    (folder / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    final = json.loads(lines[-1])["validation"]
    write(
        folder / "summary.json",
        {
            "status": "completed",
            "state": {"step": steps, "tokens_seen": tokens, "elapsed_seconds": 3600.0},
            "last_validation": final,
            "provenance": PROVENANCE,
        },
    )
    write(folder / "config.json", {"train": {"seed": seed}, "model": MODELS[arch]})
    write(folder / "environment.json", {"device": "cuda"})


def scored(splits, nll, steps, checkpoint):
    return {
        "checkpoint": "runs/x/last.pt",
        "checkpoint_sha256": checkpoint,
        "step": steps,
        "manifest_sha256": "m",
        "metrics": {split: metric(nll, 100) for split in splits},
    }


class BenchmarkV4Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.steps = 5
        for number, (arch, seed) in enumerate((a, s) for a in bench.ARCHITECTURES for s in bench.SEEDS):
            name = f"{arch}-s{seed}"
            offset = 0.5 - list(bench.ARCHITECTURES).index(arch) / 10 + (seed - 3101) / 100
            make_run(self.root / "runs" / name, arch, seed, self.steps, offset)
            write(self.root / "eval" / f"{name}-val.json", scored(bench.VALIDATION, 3.9 + offset, self.steps, name))
            write(self.root / "eval" / f"{name}-test.json", scored(bench.TEST, 4.0 + offset, self.steps, name))
        write(self.root / "bigram/validation.json", {"manifest_sha256": "m", "model_sha256": "b"})
        test = {split: metric(5.2, 100) for split in bench.TEST}
        test["pooled"] = metric(5.2, 200)
        write(self.root / "bigram/test.json", {"manifest_sha256": "m", "model_sha256": "b", "k": 20, "metrics": test})
        self.original = bench.TOTAL_STEPS
        bench.TOTAL_STEPS = self.steps
        self.addCleanup(setattr, bench, "TOTAL_STEPS", self.original)

    def collect(self):
        return bench.collect(self.root / "runs", self.root / "eval", self.root / "bigram", self.root / "out")

    def test_tables_from_collected_runs(self):
        self.collect()
        receipt = bench.tables(self.root / "out", self.root / "tables", plots=False)
        self.assertEqual(receipt["runs"], 12)
        rows = json.loads((self.root / "tables/runs.json").read_text(encoding="utf-8"))
        first = rows[0]
        self.assertEqual((first["model"], first["seed"], first["best_val_step"]), ("LSTM", 3101, 5))
        self.assertAlmostEqual(first["test"]["mean_nll"], 4.5)
        self.assertEqual(first["test"]["n_scored_tokens"], 200)
        table = (self.root / "tables/results-table.tex").read_text(encoding="utf-8")
        self.assertIn("GPT-L & ", table)
        self.assertIn("Bigram có PPL 181,27", table)
        self.assertIn("chấm đủ 200 target", table)
        self.assertEqual((self.root / "tables/per-seed.tex").read_text(encoding="utf-8").count("\\\\"), 13)
        with self.assertRaises(FileExistsError):
            bench.tables(self.root / "out", self.root / "tables", plots=False)

    def test_figures(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is optional")
        self.collect()
        bench.tables(self.root / "out", self.root / "tables")
        for name in ("validation-curves.png", "scaling-three-seeds.png"):
            self.assertGreater((self.root / "tables" / name).stat().st_size, 1000)

    def test_tensorboard(self):
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except ImportError:
            self.skipTest("tensorboard is optional")
        self.collect()
        receipt = bench.tensorboard(self.root / "out", self.root / "board")
        self.assertEqual(receipt["runs"], 12)
        directory = self.root / "board/gpt-l-s3103"
        self.assertEqual([p.name for p in directory.iterdir()], ["events.out.tfevents.0000000000.gpt-l-s3103"])
        reader = EventAccumulator(str(directory), size_guidance={"scalars": 0})
        reader.Reload()
        points = json.loads((self.root / "out/runs/gpt-l-s3103/curve.json").read_text(encoding="utf-8"))["points"]
        self.assertEqual([s.step for s in reader.Scalars("validation/nll")], [p["step"] for p in points])
        self.assertAlmostEqual(reader.Scalars("train/nll")[-1].value, points[-1]["train_nll"], places=5)
        again = bench.tensorboard(self.root / "out", self.root / "board-again")
        self.assertEqual(receipt["files"], again["files"])
        with self.assertRaises(FileExistsError):
            bench.tensorboard(self.root / "out", self.root / "board")

    def test_gap_in_the_log_is_rejected(self):
        log = self.root / "runs/gpt-m-s3102/metrics.jsonl"
        lines = log.read_text(encoding="utf-8").splitlines()
        log.write_text("\n".join(lines[:2] + lines[3:]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.collect()

    def test_test_scored_on_an_earlier_checkpoint_is_rejected(self):
        path = self.root / "eval/gpt-s-s3101-test.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["step"] = self.steps - 1
        path.write_text(json.dumps(record), encoding="utf-8")
        self.collect()
        with self.assertRaises(ValueError):
            bench.tables(self.root / "out", self.root / "tables", plots=False)


if __name__ == "__main__":
    unittest.main()

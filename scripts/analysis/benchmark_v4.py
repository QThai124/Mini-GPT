"""Collect and tabulate the v4 benchmark: bigram, LSTM and GPT-S/M/L on the v4 Wikipedia data.

Every neural run trains 116,124 updates (6 epochs) on the same data and is scored
at its last checkpoint. Test pools the ``test`` and ``test_new`` splits.

    python -m scripts.analysis.benchmark_v4 collect --runs RUNS --eval EVAL --bigram BIGRAM --output outputs/benchmark-v4-20261208
    python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables
    python -m scripts.analysis.benchmark_v4 tensorboard --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tensorboard

``collect`` copies each run's config, environment and summary, keeps the validation
curve from ``metrics.jsonl`` after auditing every update, and adds the held-out
scores written by ``scripts.analysis.heldout_nll``. ``tables`` rebuilds the report tables and
figures from those files only; it trains and scores nothing. ``tensorboard`` writes the
saved curves of the twelve runs as TensorBoard event files.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

ARCHITECTURES = {"lstm": "LSTM", "gpt-s": "GPT-S", "gpt-m": "GPT-M", "gpt-l": "GPT-L"}
SEEDS = (3101, 3102, 3103)
TOTAL_STEPS = 116124
VALIDATION = ("val", "val_new")
TEST = ("test", "test_new")


def run_names():
    return [f"{arch}-s{seed}" for arch in ARCHITECTURES for seed in SEEDS]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_metric(metric):
    require(
        metric["n_scored_tokens"] > 0 and math.isfinite(metric["mean_nll"]) and metric["mean_nll"] >= 0,
        "Invalid metric",
    )
    require(
        math.isclose(metric["sum_nll"] / metric["n_scored_tokens"], metric["mean_nll"], rel_tol=1e-9),
        "Weighted NLL differs",
    )


def curve(metrics_path, summary):
    """Audit every update of a run and keep the points where validation was scored."""
    points, tokens, step, peak = [], 0, 0, 0
    with Path(metrics_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            step += 1
            require(row["step"] == step, f"Missing or repeated update near {step}")
            tokens += row["train"]["n_scored_tokens"]
            require(row["tokens_seen"] == tokens, f"Cumulative targets differ at {step}")
            check_metric(row["train"])
            peak = max(peak, row.get("peak_vram_bytes") or 0)
            if "validation" in row:
                check_metric(row["validation"])
                points.append(
                    {
                        "step": step,
                        "tokens_seen": tokens,
                        "learning_rate": row["learning_rate"],
                        "train_nll": row["train"]["mean_nll"],
                        "val_nll": row["validation"]["mean_nll"],
                        "val_targets": row["validation"]["n_scored_tokens"],
                    }
                )
    require(step == summary["state"]["step"] and tokens == summary["state"]["tokens_seen"], "Log and summary differ")
    require(points and points[-1]["step"] == step, "Final update has no validation")
    require(
        math.isclose(points[-1]["val_nll"], summary["last_validation"]["mean_nll"], rel_tol=1e-12),
        "Final validation differs from the summary",
    )
    return {"updates": step, "targets": tokens, "peak_vram_bytes": peak, "points": points}


def collect(runs, evaluations, bigram, output):
    """Copy the records of every run into ``output``; ``runs`` holds one directory per run name."""
    runs, evaluations, bigram, output = Path(runs), Path(evaluations), Path(bigram), Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory; existing evidence is preserved")
    for name in run_names():
        source, target = runs / name, output / "runs" / name
        target.mkdir(parents=True)
        for file in ("config.json", "environment.json", "summary.json"):
            shutil.copyfile(source / file, target / file)
        summary = read_json(source / "summary.json")
        require(summary["status"] == "completed", f"{name} is not completed")
        record = curve(source / "metrics.jsonl", summary)
        record["metrics_sha256"] = sha256(source / "metrics.jsonl")
        write_json(target / "curve.json", record)
        for part in ("val", "test"):
            shutil.copyfile(evaluations / f"{name}-{part}.json", target / f"{part}.json")
    (output / "bigram").mkdir(parents=True)
    for file in ("validation.json", "test.json"):
        shutil.copyfile(bigram / file, output / "bigram" / file)
    return output


def pooled(metrics, splits):
    total = math.fsum(metrics[split]["sum_nll"] for split in splits)
    targets = sum(metrics[split]["n_scored_tokens"] for split in splits)
    return {
        "sum_nll": total,
        "n_scored_tokens": targets,
        "mean_nll": total / targets,
        "perplexity": math.exp(total / targets),
    }


def parameters(model_config):
    from train.common import create_model

    return sum(p.numel() for p in create_model(model_config).parameters())


def load(source):
    """Rows for every run after the cross-run checks, and the bigram result."""
    source, sources, rows, signature = Path(source), {}, [], None

    def read(relative):
        path = source / relative
        sources[relative] = sha256(path)
        return read_json(path)

    for arch, label in ARCHITECTURES.items():
        for seed in SEEDS:
            name = f"{arch}-s{seed}"
            config, summary = read(f"runs/{name}/config.json"), read(f"runs/{name}/summary.json")
            history, val, test = (
                read(f"runs/{name}/curve.json"),
                read(f"runs/{name}/val.json"),
                read(f"runs/{name}/test.json"),
            )
            provenance = summary["provenance"]
            current = {
                key: provenance[key]
                for key in ("manifest_sha256", "tokenizer_sha256", "split_sha256", "context_length")
            }
            signature = signature or current
            require(current == signature, f"{name}: data provenance differs")
            require(config["train"]["seed"] == seed, f"{name}: wrong seed")
            require(config["model"]["model_type"] == ("lstm" if arch == "lstm" else "gpt"), f"{name}: wrong model type")
            require(summary["status"] == "completed" and summary["state"]["step"] == TOTAL_STEPS, f"{name}: incomplete")
            require(history["updates"] == TOTAL_STEPS, f"{name}: curve incomplete")
            for scored, splits in ((val, VALIDATION), (test, TEST)):
                require(set(scored["metrics"]) == set(splits), f"{name}: wrong scored splits")
                require(scored["step"] == TOTAL_STEPS, f"{name}: scored checkpoint is not the last one")
                require(scored["manifest_sha256"] == signature["manifest_sha256"], f"{name}: scored on other data")
                for split in splits:
                    check_metric(scored["metrics"][split])
            require(val["checkpoint_sha256"] == test["checkpoint_sha256"], f"{name}: val and test checkpoints differ")
            best = min(history["points"], key=lambda point: point["val_nll"])
            rows.append(
                {
                    "model": label,
                    "architecture": arch,
                    "seed": seed,
                    "parameters": parameters(config["model"]),
                    "checkpoint_sha256": test["checkpoint_sha256"],
                    "test": pooled(test["metrics"], TEST),
                    "test_splits": {s: test["metrics"][s]["perplexity"] for s in TEST},
                    "validation": pooled(val["metrics"], VALIDATION),
                    "best_val_step": best["step"],
                    "best_val_nll": best["val_nll"],
                    "final_val_nll": history["points"][-1]["val_nll"],
                    "hours": summary["state"]["elapsed_seconds"] / 3600,
                    "targets": history["targets"],
                    "peak_vram_gb": history["peak_vram_bytes"] / 2**30,
                }
            )
    require(len({row["targets"] for row in rows}) == 1, "Unequal training budgets")
    for key in ("test", "validation"):
        require(len({row[key]["n_scored_tokens"] for row in rows}) == 1, f"Unequal {key} targets")
    bigram_val, bigram_test = read("bigram/validation.json"), read("bigram/test.json")
    require(
        bigram_val["manifest_sha256"] == bigram_test["manifest_sha256"] == signature["manifest_sha256"],
        "Bigram scored on other data",
    )
    require(bigram_val["model_sha256"] == bigram_test["model_sha256"], "Bigram model differs between val and test")
    bigram = {
        "k": bigram_test["k"],
        "test": bigram_test["metrics"]["pooled"],
        "test_splits": {s: bigram_test["metrics"][s]["perplexity"] for s in TEST},
    }
    require(bigram["test"]["n_scored_tokens"] == rows[0]["test"]["n_scored_tokens"], "Bigram test targets differ")
    return rows, bigram, sources


def aggregate(rows):
    result = []
    for arch, label in ARCHITECTURES.items():
        group = [row for row in rows if row["architecture"] == arch]
        require(len({row["parameters"] for row in group}) == 1, "Architecture changed across seeds")
        item = {"model": label, "parameters": group[0]["parameters"], "runs": len(group)}
        for key, value in (
            ("test_nll", lambda r: r["test"]["mean_nll"]),
            ("test_ppl", lambda r: r["test"]["perplexity"]),
            ("val_ppl", lambda r: r["validation"]["perplexity"]),
            ("best_val_nll", lambda r: r["best_val_nll"]),
            ("final_val_nll", lambda r: r["final_val_nll"]),
            ("hours", lambda r: r["hours"]),
        ):
            values = [value(row) for row in group]
            item[key + "_mean"], item[key + "_sd"] = statistics.mean(values), statistics.stdev(values)
        result.append(item)
    return result


def comma(number, digits):
    return f"{number:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def main_table(summary, bigram, targets, test_targets):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Tham số (triệu) & Test NLL & Test PPL & Thời gian (giờ)\\",
        r"\midrule",
    ]
    for item in summary:
        lines.append(
            f"{item['model']} & {item['parameters'] / 1e6:.2f} & {item['test_nll_mean']:.4f} $\\pm$ "
            f"{item['test_nll_sd']:.4f} & {item['test_ppl_mean']:.3f} $\\pm$ {item['test_ppl_sd']:.3f} & "
            f"{item['hours_mean']:.2f} $\\pm$ {item['hours_sd']:.2f}\\\\"
        )
    caption = (
        f"Mean $\\pm$ SD mẫu trên ba seed, chấm ở checkpoint cuối. Mỗi run học {comma(targets, 0)} target "
        f"(6 epoch dữ liệu v4); test gộp hai phần test, chấm đủ {comma(test_targets, 0)} target. Bigram có PPL "
        f"{comma(bigram['test']['perplexity'], 2)}. Các run chạy song song trên một GPU nên thời gian chỉ để tham khảo."
    )
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + "}", r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def seed_table(rows):
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Model & Seed & Best val step & Test PPL\\",
        r"\midrule",
    ]
    for seed in SEEDS:
        for row in (r for r in rows if r["seed"] == seed):
            lines.append(f"{row['model']} & {seed} & {row['best_val_step']} & {row['test']['perplexity']:.3f}\\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Toàn bộ 12 run; test chấm ở checkpoint cuối, không chọn seed hay checkpoint theo test.}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def figures(source, rows, summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"LSTM": "#7f7f7f", "GPT-S": "#1f77b4", "GPT-M": "#2ca02c", "GPT-L": "#d62728"}
    figure, axis = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    for arch, label in ARCHITECTURES.items():
        curves = [read_json(Path(source) / f"runs/{arch}-s{seed}/curve.json")["points"] for seed in SEEDS]
        steps = [point["step"] for point in curves[0]]
        require(all([p["step"] for p in c] == steps for c in curves), "Validation steps differ across seeds")
        values = list(zip(*[[point["val_nll"] for point in c] for c in curves]))
        mean = [statistics.mean(v) for v in values]
        sd = [statistics.stdev(v) for v in values]
        axis.plot(steps, mean, color=colors[label], label=label, linewidth=1.2)
        axis.fill_between(
            steps,
            [m - s for m, s in zip(mean, sd)],
            [m + s for m, s in zip(mean, sd)],
            color=colors[label],
            alpha=0.25,
            linewidth=0,
        )
    axis.set_xlabel("Update")
    axis.set_ylabel("Validation NLL (nat/token)")
    axis.set_ylim(top=5.0)
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(Path(output) / "validation-curves.png", metadata={"Software": None})
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.0, 3.2), dpi=200)
    gpt = [item for item in summary if item["model"].startswith("GPT")]
    sizes = [item["parameters"] / 1e6 for item in gpt]
    for key, label, marker in (("best_val_nll", "Validation tốt nhất", "o"), ("final_val_nll", "Cuối ngân sách", "s")):
        axis.errorbar(
            sizes,
            [item[key + "_mean"] for item in gpt],
            yerr=[item[key + "_sd"] for item in gpt],
            marker=marker,
            capsize=3,
            linewidth=1,
            label=label,
        )
    for size, item in zip(sizes, gpt):
        axis.annotate(
            item["model"], (size, item["final_val_nll_mean"]), textcoords="offset points", xytext=(4, 6), fontsize=8
        )
    axis.set_xlabel("Tham số (triệu)")
    axis.set_ylabel("Validation NLL")
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(Path(output) / "scaling-three-seeds.png", metadata={"Software": None})
    plt.close(figure)


def tables(source, output, *, plots=True):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory; existing evidence is preserved")
    rows, bigram, sources = load(source)
    summary = aggregate(rows)
    output.mkdir(parents=True)
    write_json(output / "runs.json", rows)
    write_json(output / "aggregate.json", {"architectures": summary, "bigram": bigram})
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "model",
            "seed",
            "parameters",
            "test_ppl",
            "test_nll",
            "val_ppl",
            "best_val_step",
            "best_val_nll",
            "final_val_nll",
            "hours",
            "peak_vram_gb",
            "checkpoint_sha256",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{k: row[k] for k in fields if k in row},
                    "test_ppl": row["test"]["perplexity"],
                    "test_nll": row["test"]["mean_nll"],
                    "val_ppl": row["validation"]["perplexity"],
                }
            )
    (output / "results-table.tex").write_text(
        main_table(summary, bigram, rows[0]["targets"], rows[0]["test"]["n_scored_tokens"]), encoding="utf-8"
    )
    (output / "per-seed.tex").write_text(seed_table(rows), encoding="utf-8")
    if plots:
        figures(source, rows, summary, output)
    receipt = {
        "status": "verified",
        "runs": len(rows),
        "bigram_test_ppl": bigram["test"]["perplexity"],
        "sources": sources,
        "scope": "Tables rebuilt from saved records; no training or scoring.",
    }
    write_json(output / "verification.json", receipt)
    return receipt


def tensorboard(source, output):
    """Write the saved curve of every run as one TensorBoard event file and read each back.

    A curve keeps a point every 1,000 updates and at the end of each epoch (training NLL of
    that update's batch, validation NLL, learning rate and targets seen). It keeps no clock,
    so every event has wall time 0 and the file name carries the run name instead of a time
    and host name.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory; existing evidence is preserved")
    load(source)
    output.mkdir(parents=True)
    files = {}
    for name in run_names():
        points = read_json(source / f"runs/{name}/curve.json")["points"]
        directory = output / name
        directory.mkdir()
        path = directory / f"events.out.tfevents.0000000000.{name}"
        writer = RecordWriter(path.open("wb"))
        writer.write(Event(wall_time=0.0, file_version="brain.Event:2").SerializeToString())
        for point in points:
            values = [
                Summary.Value(tag="train/nll", simple_value=point["train_nll"]),
                Summary.Value(tag="validation/nll", simple_value=point["val_nll"]),
                Summary.Value(tag="train/learning_rate", simple_value=point["learning_rate"]),
                Summary.Value(tag="train/targets_seen", simple_value=point["tokens_seen"]),
            ]
            event = Event(wall_time=0.0, step=point["step"], summary=Summary(value=values))
            writer.write(event.SerializeToString())
        writer.close()
        reader = EventAccumulator(str(directory), size_guidance={"scalars": 0})
        reader.Reload()
        scalars = reader.Scalars("validation/nll")
        require(len(scalars) == len(points), f"{name}: TensorBoard lost points")
        require(scalars[-1].step == TOTAL_STEPS, f"{name}: TensorBoard misses the last update")
        require(math.isclose(scalars[-1].value, points[-1]["val_nll"], rel_tol=1e-6), f"{name}: validation differs")
        files[name] = {"points": len(points), "sha256": sha256(path)}
    receipt = {
        "status": "verified",
        "runs": len(files),
        "files": files,
        "scope": "Event files written from the saved curves; no training or scoring.",
    }
    write_json(output / "verification.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("collect")
    gather.add_argument("--runs", type=Path, required=True)
    gather.add_argument("--eval", type=Path, required=True)
    gather.add_argument("--bigram", type=Path, required=True)
    gather.add_argument("--output", type=Path, required=True)
    build = commands.add_parser("tables")
    build.add_argument("--source", type=Path, default=Path("outputs/benchmark-v4-20261208"))
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--no-plots", action="store_true")
    board = commands.add_parser("tensorboard")
    board.add_argument("--source", type=Path, default=Path("outputs/benchmark-v4-20261208"))
    board.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        print(collect(args.runs, args.eval, args.bigram, args.output))
    elif args.command == "tensorboard":
        receipt = tensorboard(args.source, args.output)
        print(json.dumps({"status": receipt["status"], "runs": receipt["runs"], "output": str(args.output)}))
    else:
        receipt = tables(args.source, args.output, plots=not args.no_plots)
        print(json.dumps({"status": receipt["status"], "runs": receipt["runs"], "output": str(args.output)}))


if __name__ == "__main__":
    main()

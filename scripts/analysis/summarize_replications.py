"""Verify all 12 frozen runs and publish every seed plus sample SD."""

import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from train.common import write_json

NAMES = {"lstm": "LSTM", "gpt_small": "GPT-S", "gpt_medium": "GPT-M", "gpt_large": "GPT-L"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    out = Path("outputs/multiseed-5090")
    out.mkdir(exist_ok=True)
    records, checks = [], []
    assert read("runs/replications-v2/progress.json")["status"] == "completed"
    for seed in (42, 43, 44):
        parent = Path("runs/5090-v2" if seed == 42 else "runs/replications-v2")
        for name, label in NAMES.items():
            folder = parent / f"{name}-seed{seed}"
            summary, val, test = [read(folder / (f + ".json")) for f in ("summary", "validation", "test")]
            events = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            assert summary["status"] == "completed"
            assert [r["step"] for r in events] == list(range(1, 5631))
            assert summary["state"]["tokens_seen"] == sum(r["train"]["n_scored_tokens"] for r in events) == 21470230
            assert val["n_scored_tokens"] == 119909 and test["n_scored_tokens"] == 123408
            assert val["mean_nll"] == summary["state"]["best_val_loss"]
            assert val["checkpoint_sha256"] == test["checkpoint_sha256"]
            assert all(math.isfinite(r["gradient_norm"]) and math.isfinite(r["train"]["mean_nll"]) for r in events)
            for epoch in range(10):
                assert sum(r["train"]["n_scored_tokens"] for r in events[epoch*563:(epoch+1)*563]) == 2147023
            for filename in ("best.pt", "last.pt"):
                path = folder / filename
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if filename == "best.pt":
                    assert digest == test["checkpoint_sha256"]
                checks.append({"path": str(path), "sha256": digest, "bytes": path.stat().st_size})
            target = out / f"{name}-seed{seed}"
            target.mkdir(exist_ok=True)
            for filename in ("config.json", "summary.json", "environment.json", "validation.json", "test.json"):
                shutil.copyfile(folder / filename, target / filename)
            records.append({"model": label, "seed": seed, "parameters": test["parameters"],
                            "val_nll": val["mean_nll"], "best_step": val["step"],
                            "test_nll": test["mean_nll"], "test_ppl": test["perplexity"],
                            "trainer_seconds": summary["state"]["elapsed_seconds"],
                            "peak_GiB": max(e["peak_vram_bytes"] for e in events)/2**30})
    aggregate = []
    for label in NAMES.values():
        rows = [r for r in records if r["model"] == label]
        result = {"model": label, "n": 3, "parameters": rows[0]["parameters"]}
        for key in ("val_nll", "test_nll", "test_ppl", "trainer_seconds", "peak_GiB"):
            result[key + "_mean"] = statistics.mean(r[key] for r in rows)
            result[key + "_sample_sd"] = statistics.stdev(r[key] for r in rows)
        aggregate.append(result)
    write_json(out / "runs.json", records)
    write_json(out / "aggregate.json", aggregate)
    write_json(out / "checkpoint-verification.json", checks)
    for filename, rows in (("runs.csv", records), ("aggregate.csv", aggregate)):
        with (out / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    for filename in ("design-lock.json", "selection-lock.json", "progress.json"):
        shutil.copyfile(Path("runs/replications-v2") / filename, out / filename)
    lines = ["# Kết quả ba seed trên RTX 5090", "", "Seed 42, 43, 44; mỗi run 10 epoch, 5.630 update và 21.470.230 target. Checkpoint chọn bằng validation; mọi test đủ 123.408 target. Không chọn seed tốt nhất theo test. SD mẫu dùng mẫu số n−1; n=3 nhỏ, không kết luận ý nghĩa thống kê.", "", "| Model | Test NLL (mean ± SD) | Test PPL (mean ± SD) | Phút trainer (mean ± SD) |", "|---|---:|---:|---:|"]
    for r in aggregate:
        lines.append(f"| {r['model']} | {r['test_nll_mean']:.4f} ± {r['test_nll_sample_sd']:.4f} | {r['test_ppl_mean']:.3f} ± {r['test_ppl_sample_sd']:.3f} | {r['trainer_seconds_mean']/60:.2f} ± {r['trainer_seconds_sample_sd']/60:.2f} |")
    lines += ["", "PPL mean là trung bình PPL của từng run, không phải exp(trung bình NLL). Bigram cố định: 200,5094; không nhân thành ba seed giả. GPT-L có PPL trung bình thấp nhất trong tập cấu hình đã đo; GPT-M/L sát nhau, không suy ra quy luật scaling hay lợi thế tổng quát từ ba seed. Thời gian LSTM bị ảnh hưởng lựa chọn native CUDA để đạt resume, không đại diện tốc độ LSTM cuDNN tối ưu.", "", "## Từng run", "", "| Model | Seed | Best step | Val NLL | Test PPL |", "|---|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"| {r['model']} | {r['seed']} | {r['best_step']} | {r['val_nll']:.6f} | {r['test_ppl']:.6f} |")
    lines += ["", "Toàn bộ 24 checkpoint best/last đã kiểm tra SHA-256; hash best khớp validation/test. Nguồn benchmark đóng băng riêng với mã demo/runtime mới. Các số đo là huấn luyện thật, không phải pilot. Không thay siêu tham số sau khi xem test seed42; seed43/44 là phép lặp thiết kế cố định đã khóa trước khi chạy.", ""]
    Path("docs/RESULTS_MULTISEED.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()

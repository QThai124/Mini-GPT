"""Write test-open-lock.json once every benchmark v4 run has completed and been scored on validation.

    python -m scripts.analysis.benchmark_v4_lock --work-dir WORK

WORK holds runs/NAME/ (scripts.train run directories), eval/NAME-val.json (scripts.analysis.heldout_nll on val and
val_new) and bigram/ (scripts.training.bigram_v4 fit). The lock lists the sha256 of every scored last.pt, the bigram
model and k, the manifest, and the validation score files. Test splits are scored only for the checkpoints
listed here (docs/TRAINING_GUIDE.md).
"""

import argparse, datetime, hashlib, json
from pathlib import Path

NAMES = [f"{a}-s{s}" for a in ("lstm", "gpt-s", "gpt-m", "gpt-l") for s in (3101, 3102, 3103)]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    W = parser.parse_args().work_dir
    out = W / "test-open-lock.json"
    if out.exists():
        raise SystemExit("lock exists")
    runs = {}
    for name in NAMES:
        summary = json.loads((W / "runs" / name / "summary.json").read_text())
        if summary["status"] != "completed" or summary["state"]["step"] != 116124:
            raise SystemExit(f"{name} not completed")
        checkpoint = sha(W / "runs" / name / "last.pt")
        val = json.loads((W / "eval" / f"{name}-val.json").read_text())
        if val["checkpoint_sha256"] != checkpoint or val["step"] != 116124:
            raise SystemExit(f"{name}: validation scored another checkpoint")
        runs[name] = {"last_pt_sha256": checkpoint, "val_file_sha256": sha(W / "eval" / f"{name}-val.json")}
    bigram = json.loads((W / "bigram" / "validation.json").read_text())
    lock = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "rule": "test and test_new are scored once for exactly these checkpoints and this bigram; nothing is retrained, reselected or changed afterwards",
        "manifest_sha256": bigram["manifest_sha256"],
        "runs": runs,
        "bigram": {"model_sha256": sha(W / "bigram" / "bigram.json.gz"), "k": bigram["k_selected"]},
    }
    out.write_text(json.dumps(lock, indent=2) + "\n")
    out.chmod(0o444)
    print(sha(out))


if __name__ == "__main__":
    main()

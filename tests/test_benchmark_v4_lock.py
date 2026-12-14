import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.analysis import benchmark_v4_lock

NAMES = [f"{a}-s{s}" for a in ("lstm", "gpt-s", "gpt-m", "gpt-l") for s in (3101, 3102, 3103)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BenchmarkLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        for name in NAMES:
            run = self.work / "runs" / name
            run.mkdir(parents=True)
            (run / "last.pt").write_bytes(name.encode())
            (run / "summary.json").write_text(json.dumps({"status": "completed", "state": {"step": 116124}}))
            (self.work / "eval").mkdir(exist_ok=True)
            (self.work / "eval" / f"{name}-val.json").write_text(
                json.dumps({"checkpoint_sha256": sha(run / "last.pt"), "step": 116124})
            )
        (self.work / "bigram").mkdir()
        (self.work / "bigram" / "bigram.json.gz").write_bytes(b"bigram")
        (self.work / "bigram" / "validation.json").write_text(json.dumps({"manifest_sha256": "m", "k_selected": 5}))

    def tearDown(self):
        lock = self.work / "test-open-lock.json"
        if lock.exists():
            os.chmod(lock, stat.S_IWRITE | stat.S_IREAD)
        self.tmp.cleanup()

    def run_lock(self):
        with patch.object(sys, "argv", ["benchmark_v4_lock", "--work-dir", str(self.work)]):
            benchmark_v4_lock.main()

    def test_lock_lists_every_checkpoint_once(self):
        self.run_lock()
        lock = json.loads((self.work / "test-open-lock.json").read_text())
        self.assertEqual(sorted(lock["runs"]), sorted(NAMES))
        self.assertEqual(lock["runs"]["gpt-l-s3103"]["last_pt_sha256"], sha(self.work / "runs/gpt-l-s3103/last.pt"))
        self.assertEqual(lock["bigram"], {"model_sha256": sha(self.work / "bigram/bigram.json.gz"), "k": 5})
        with self.assertRaises(SystemExit):  # written once
            self.run_lock()

    def test_unfinished_or_rescored_run_is_refused(self):
        (self.work / "runs/lstm-s3102/summary.json").write_text(json.dumps({"status": "paused", "state": {"step": 9}}))
        with self.assertRaises(SystemExit):
            self.run_lock()
        (self.work / "runs/lstm-s3102/summary.json").write_text(
            json.dumps({"status": "completed", "state": {"step": 116124}})
        )
        (self.work / "runs/gpt-m-s3101/last.pt").write_bytes(b"another checkpoint")
        with self.assertRaises(SystemExit):
            self.run_lock()
        self.assertFalse((self.work / "test-open-lock.json").exists())


if __name__ == "__main__":
    unittest.main()

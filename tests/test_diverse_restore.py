import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from data.restore_diverse_vi import local_path, restore


class RestoreCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.package = self.root / "datasets/diverse-vi-100m"
        self.package.mkdir(parents=True)
        self.raw = "Một câu tiếng Việt được chia qua hai phần.\n".encode()
        self.target = self.root / "outputs/diverse-vi-100m/train.jsonl"
        parts = []
        for index, chunk in enumerate((self.raw[:2], self.raw[2:])):
            part = self.package / f"{index}.gz"
            part.write_bytes(gzip.compress(chunk, mtime=0))
            parts.append(dict(file=part.name, sha256=hashlib.sha256(part.read_bytes()).hexdigest()))
        receipt = dict(schema=1, manifest="outputs/diverse-vi-100m/manifest.json", files=[dict(
            target=self.target.relative_to(self.root).as_posix(), bytes=len(self.raw),
            sha256=hashlib.sha256(self.raw).hexdigest(), parts=parts)])
        (self.package / "distribution.json").write_text(json.dumps(receipt), encoding="utf-8")

    def test_split_inside_utf8_sequence_and_idempotent_restore(self):
        restore(self.root)
        self.assertEqual(self.target.read_bytes(), self.raw)
        restore(self.root)
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_corruption_never_publishes_partial_target(self):
        (self.package / "1.gz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Corrupt compressed part"):
            restore(self.root)
        self.assertFalse(self.target.exists())

    def test_existing_different_file_is_preserved(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"keep these bytes")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            restore(self.root)
        self.assertEqual(self.target.read_bytes(), b"keep these bytes")

    def test_escape_outside_project_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "escapes project"):
            local_path(self.root, "../outside.txt")

    def test_corrupt_shard_is_detected_even_after_restore(self):
        restore(self.root)
        (self.package / "1.gz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Corrupt compressed part"):
            restore(self.root)

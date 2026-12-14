"""Ensure a new split gets its own tokenizer, manifest and loader provenance."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from data.next_token_dataset import NextTokenDataset
from data.prepare_grouped_dataset import prepare_dataset
from data.split_grouped_vi_wikipedia import create_splits
from data.split_vi_wikipedia import digest

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "outputs/ngay-2/tokenizer-v1/tokenizer.json"


class DatasetVersionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.rows = [
            {
                "id": str(i),
                "title": f"Article {i}",
                "url": f"https://example.org/{i}",
                "text": f"Nội dung riêng của bài {i}, chỉ số {i * 11}.",
            }
            for i in range(70)
        ]
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows).encode("utf-8")
        self.folder = self.root / "outputs/v2-grouped"
        create_splits(raw, self.folder / "splits")
        reference = json.loads((ROOT / "outputs/ngay-2/manifest-v1.json").read_text(encoding="utf-8"))
        reference["cleaning"]["cleaned_sha256"] = digest(raw)
        path = self.root / "outputs/ngay-2/manifest-v1.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(reference), encoding="utf-8")

    def prepare_fixture(self):
        seen = []

        def fake_training(texts):
            seen.extend(texts)
            # Reuse a frozen vocab to keep this test fast; real BPE is exercised
            # by the full corpus preparation, not by this data-routing test.
            return Tokenizer.from_file(str(TOKENIZER))

        with patch("data.prepare_grouped_dataset.train_tokenizer", side_effect=fake_training):
            manifest = prepare_dataset(self.root)
        return manifest, seen

    def test_only_train_reaches_tokenizer_and_loader_uses_selected_manifest(self):
        manifest, seen = self.prepare_fixture()
        expected_train = [
            json.loads(line)["text"] for line in (self.folder / "splits/train.jsonl").read_bytes().splitlines()
        ]
        self.assertEqual(seen, expected_train)
        held_out = {
            json.loads(line)["text"]
            for name in ("val", "test")
            for line in (self.folder / f"splits/{name}.jsonl").read_bytes().splitlines()
        }
        self.assertTrue(set(seen).isdisjoint(held_out))
        self.assertEqual(manifest["version"], "v2-grouped")
        for split in ("train", "val", "test"):
            dataset = NextTokenDataset(split, self.root, manifest_path="outputs/v2-grouped/manifest.json")
            self.assertEqual(dataset.target_count, manifest["split"]["files"][split]["expected_targets_with_eos"])
            self.assertEqual(sum(len(dataset[i]["targets"]) for i in range(len(dataset))), dataset.target_count)
        # The untouched default must still refer to v1, not silently switch to v2.
        with self.assertRaises(FileNotFoundError):
            NextTokenDataset("train", self.root)

    def test_wrong_split_hash_is_rejected_before_training(self):
        with (self.folder / "splits/test.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with patch("data.prepare_grouped_dataset.train_tokenizer") as training:
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_dataset(self.root)
            training.assert_not_called()
        self.assertFalse((self.folder / "tokenizer").exists())
        self.assertFalse((self.folder / "manifest.json").exists())

    def test_existing_dataset_cannot_be_retrained_in_place(self):
        self.prepare_fixture()
        original = (self.folder / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_dataset(self.root)
        self.assertEqual(original, (self.folder / "manifest.json").read_bytes())

    def test_loader_rejects_tokenizer_from_another_version(self):
        self.prepare_fixture()
        path = self.folder / "tokenizer/tokenizer.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "checksum"):
            NextTokenDataset("train", self.root, manifest_path="outputs/v2-grouped/manifest.json")


if __name__ == "__main__":
    unittest.main()

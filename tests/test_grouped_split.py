"""Regression checks for keeping repeated templates out of other splits."""

import json
import random
import tempfile
import unittest
import unicodedata
from pathlib import Path

from data.split_grouped_vi_wikipedia import (
    audit_splits,
    create_splits,
    group_key,
    grouped_split,
    read_source,
)
from data.split_vi_wikipedia import digest, review_repeated_templates


def article(index, text=None, title=None):
    title = title or f"Species {index}"
    return {
        "id": str(index),
        "title": title,
        "url": f"https://example.org/{index}",
        "text": text or f"{title} là một loài thuộc họ động vật X.",
    }


def corpus():
    repeated = [article(i) for i in range(20)]
    distinct = [article(i, f"Chủ đề {i} có nội dung riêng, mã số {i * 17}.") for i in range(20, 70)]
    return repeated + distinct


def encode(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


class GroupedSplitTests(unittest.TestCase):
    def test_detects_original_template_leakage(self):
        leaky = {"train": [article(1)], "val": [article(2)], "test": [article(3)]}
        self.assertEqual(review_repeated_templates(leaky)["templates_present_across_splits"], 1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit_splits(leaky)

    def test_whole_groups_and_every_article_are_preserved(self):
        rows = corpus()
        splits, groups = grouped_split(rows)
        overlaps, legacy = audit_splits(splits)
        self.assertTrue(all(splits.values()))
        flattened = [row["id"] for split in splits.values() for row in split]
        self.assertCountEqual(flattened, [row["id"] for row in rows])
        self.assertEqual(len(flattened), len(set(flattened)))
        destinations = {name for name, split in splits.items() if any(int(row["id"]) < 20 for row in split)}
        self.assertEqual(len(destinations), 1)
        self.assertEqual(max(group["article_count"] for group in groups), 20)
        self.assertEqual(legacy["templates_present_across_splits"], 0)
        self.assertTrue(all(not any(pair.values()) for pair in overlaps.values()))

    def test_seed_and_input_order_are_reproducible(self):
        rows = corpus()
        shuffled = list(rows)
        random.Random(12).shuffle(shuffled)
        self.assertEqual(grouped_split(rows, 42), grouped_split(shuffled, 42))
        self.assertNotEqual(grouped_split(rows, 42), grouped_split(rows, 43))

    def test_holdouts_receive_text_not_only_short_stubs(self):
        rows = [article(i, f"Nội dung riêng {i}. " + "x" * (5000 if i < 30 else 100)) for i in range(500)]
        splits, _ = grouped_split(rows)
        total_bytes = sum(len(row["text"].encode("utf-8")) for row in rows)
        for name in ("val", "test"):
            with self.subTest(split=name):
                byte_share = sum(len(row["text"].encode("utf-8")) for row in splits[name]) / total_bytes
                self.assertGreater(byte_share, 0.035)
                self.assertLess(byte_share, 0.065)
                self.assertGreater(len(splits[name]) / len(rows), 0.035)
                self.assertLess(len(splits[name]) / len(rows), 0.065)

    def test_unicode_and_whitespace_match_the_same_template(self):
        left = article(1, "Hà Nội là\n một thành phố.", "Hà Nội")
        right = article(2, "Huế là một thành phố.", "Huế")
        left["title"] = unicodedata.normalize("NFD", left["title"])
        self.assertEqual(group_key(left), group_key(right))

    def test_length_cutoff_and_missing_title_in_text(self):
        short = article(1, "AAA" + "x" * 246, "AAA")
        long = article(2, "BBB" + "x" * 247, "BBB")
        self.assertTrue(group_key(short).startswith("template:"))
        self.assertTrue(group_key(long).startswith("article:"))
        self.assertTrue(group_key(article(3, "Nội dung không có tiêu đề.")).startswith("article:"))

    def test_cannot_split_fewer_than_three_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "new"
            with self.assertRaisesRegex(ValueError, "three independent groups"):
                create_splits(encode([article(i) for i in range(100)]), output)
            self.assertFalse(output.exists())

    def test_three_groups_stay_nonempty_even_when_unbalanced(self):
        rows = [article(i) for i in range(100)]
        rows += [article(100, "Nội dung riêng thứ nhất."), article(101, "Nội dung riêng thứ hai.")]
        splits, _ = grouped_split(rows)
        self.assertEqual(sorted(map(len, splits.values())), [1, 1, 100])
        audit_splits(splits)

    def test_write_checksums_deduplication_and_no_overwrite(self):
        rows = corpus()
        duplicate_text = {**rows[-1], "id": "999"}
        raw = encode(rows + [rows[0], duplicate_text])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "v2"
            manifest = create_splits(raw, output)
            self.assertEqual(len(manifest["deduplication"]["removed_articles"]), 2)
            self.assertEqual(sum(x["article_count"] for x in manifest["splits"].values()), len(rows))
            self.assertEqual(manifest["version"], "v2-grouped")
            for split in manifest["splits"].values():
                self.assertEqual(digest((output / split["file"]).read_bytes()), split["sha256"])
            before = {path.name: path.read_bytes() for path in output.iterdir()}
            with self.assertRaises(FileExistsError):
                create_splits(raw, output)
            self.assertEqual(before, {path.name: path.read_bytes() for path in output.iterdir()})
            other = Path(folder) / "repeat"
            create_splits(raw, other)
            self.assertEqual(before, {path.name: path.read_bytes() for path in other.iterdir()})

    def test_invalid_record_fails_before_writing(self):
        rows = corpus()
        rows[0]["title"] = ""
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "new"
            with self.assertRaisesRegex(ValueError, "title"):
                create_splits(encode(rows), output)
            self.assertFalse(output.exists())

    def test_restores_original_order_from_verified_v1_splits(self):
        rows = corpus()
        raw = encode(rows)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = {}
            for name, subset in zip(("train", "val", "test"), (rows[::3], rows[1::3], rows[2::3])):
                data = encode(list(reversed(subset)))
                (root / f"{name}.jsonl").write_bytes(data)
                records[name] = {"file": f"{name}.jsonl", "sha256": digest(data)}
            reference = root / "reference.json"
            reference.write_text(json.dumps({"input_sha256": digest(raw), "splits": records}), encoding="utf-8")
            source = root / "source.json"
            source.write_text(
                json.dumps({"output": {"article_ids_in_file_order": [r["id"] for r in rows]}}), encoding="utf-8"
            )
            self.assertEqual(read_source(None, root, reference, source), raw)
            cleaned = root / "cleaned.jsonl"
            cleaned.write_bytes(raw)
            self.assertEqual(read_source(cleaned, None, reference, source), raw)
            cleaned.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_source(cleaned, None, reference, source)
            (root / "test.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_source(None, root, reference, source)


if __name__ == "__main__":
    unittest.main()

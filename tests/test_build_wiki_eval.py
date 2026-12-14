"""Rules of the encyclopedic evaluation builder that need no database."""

import hashlib
import json
from pathlib import Path
import unittest

from scripts.analysis.build_wiki_eval import (
    GROUPS,
    assign_split,
    birth_year,
    blocks_of,
    capitalized_runs,
    compatible,
    diverse,
    occupation_class,
    word_ngrams,
)


def row(relation, gold, sentence="", title="X"):
    return {"relation": relation, "gold": gold, "source": {"sentence": sentence, "title": title}}


class SourceRulesTests(unittest.TestCase):
    def test_birth_year_only_from_a_clear_first_date(self):
        self.assertEqual(birth_year("sinh ngày 21 tháng 9 năm 1947"), "1947")
        self.assertEqual(birth_year("2 tháng 4 năm 1805 – 4 tháng 8 năm 1875"), "1805")
        # Two dates run together: the death year must not be read as the birth year.
        self.assertIsNone(birth_year("26 tháng 1 năm 18805 tháng 4 năm 1964"))
        self.assertIsNone(birth_year("mất ngày 3 tháng 5 năm 1920"))
        self.assertIsNone(birth_year(None))

    def test_mentions_are_whole_capitalised_runs(self):
        runs = list(capitalized_runs("Tàu đi qua Thái Bình Dương. Bình Dương là một tỉnh."))
        self.assertIn("Thái Bình Dương", runs)
        self.assertEqual(runs.count("Bình Dương"), 1)
        self.assertEqual(
            word_ngrams("trong chiến tranh Việt Nam.", [4]), {"trong chiến tranh Việt", "chiến tranh Việt Nam"}
        )

    def test_occupation_and_groups(self):
        self.assertEqual(occupation_class("nữ diễn viên điện ảnh"), "diễn viên")
        self.assertIsNone(occupation_class("nhà hoạt động"))
        self.assertEqual(GROUPS["country"].search(" là một đảo quốc nằm").group("kind"), "đảo quốc")
        self.assertIsNone(GROUPS["science"].search(" là một đảo quốc nằm"))
        self.assertIsNone(GROUPS["history"].search(" là một sự kiện đấu vật"))


class BlockTests(unittest.TestCase):
    def test_answers_that_can_both_be_true_never_share_a_block(self):
        self.assertFalse(compatible(row("occupation", " vận động viên"), row("occupation", " cầu thủ bóng đá")))
        self.assertFalse(compatible(row("nationality", " Mỹ"), row("nationality", " Hoa Kỳ")))
        self.assertFalse(
            compatible(
                row("occupation", " nhà vật lý"),
                row("occupation", " nhà hóa học", "là một nhà hóa học và nhà vật lý học"),
            )
        )
        self.assertTrue(compatible(row("occupation", " ca sĩ"), row("occupation", " họa sĩ")))

    def test_birth_years_share_a_century_and_differ_by_five(self):
        self.assertTrue(compatible(row("birth_year", " 1947"), row("birth_year", " 1952")))
        self.assertFalse(compatible(row("birth_year", " 1947"), row("birth_year", " 1950")))
        self.assertFalse(compatible(row("birth_year", " 1899"), row("birth_year", " 1910")))

    def test_blocks_fill_in_priority_order(self):
        rows = [row("capital", f" {name}") for name in ("A", "B", "A", "C", "D", "E", "F")]
        blocks = blocks_of(rows, 3, 6)
        self.assertEqual([[r["gold"].strip() for r in block] for block in blocks], [["A", "B", "C"], ["A", "D", "E"]])


class SelectionTests(unittest.TestCase):
    def test_diverse_alternates_families_then_kinds(self):
        items = [
            {"kind": kind, "title": title}
            for kind, title in [
                ("đại dương", "A"),
                ("đại dương", "B"),
                ("lục địa", "C"),
                ("nguyên tố", "D"),
                ("ngành khoa học", "F"),
            ]
        ]
        self.assertEqual([i["title"] for i in diverse(items, 4)], ["A", "D", "C", "F"])
        self.assertEqual(len(diverse(items, 10)), 5)

    def test_split_is_stratified_and_fixed(self):
        rows = [{"relation": r, "block": f"{r}-{n}"} for r in ("a", "b") for n in range(10)]
        assign_split(rows, "relation", lambda r: r["block"], 0.4)
        first = [r["split"] for r in rows]
        assign_split(rows, "relation", lambda r: r["block"], 0.4)
        self.assertEqual([r["split"] for r in rows], first)
        for relation in ("a", "b"):
            self.assertEqual(sum(r["split"] == "dev" for r in rows if r["relation"] == relation), 4)

    def test_forced_units_count_against_their_own_stratum(self):
        rows = [{"group": "g", "title": f"{flag}{n}", "local": flag == "v"} for flag in "vw" for n in range(5)]
        assign_split(rows, "group", lambda r: r["title"], 0.5, stratum=lambda r: r["local"], forced={"w0", "w1"})
        dev = [r for r in rows if r["split"] == "dev"]
        self.assertEqual(len(dev), 5)
        self.assertTrue({"w0", "w1"} <= {r["title"] for r in dev})
        self.assertIn(sum(r["local"] for r in dev), (2, 3))
        rows = [{"group": "g", "title": f"w{n}", "local": n == 0} for n in range(10)]
        assign_split(rows, "group", lambda r: r["title"], 0.5, stratum=lambda r: r["local"], forced={"w0", "w1"})
        self.assertEqual(sum(r["split"] == "dev" for r in rows), 5)


class LockedSetTests(unittest.TestCase):
    """configs/wiki-eval-v1 is the locked set: its files must match the hashes the builder recorded."""

    directory = Path(__file__).resolve().parents[1] / "configs" / "wiki-eval-v1"

    def test_files_match_the_recorded_hashes(self):
        summary = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        for name, digest in summary["outputs_sha256"].items():
            self.assertEqual(hashlib.sha256((self.directory / name).read_bytes()).hexdigest(), digest, name)
        review = summary["inputs_sha256"]["configs/wiki-eval-v1/review.json"]
        self.assertEqual(hashlib.sha256((self.directory / "review.json").read_bytes()).hexdigest(), review)

    def test_subjects_seen_while_building_are_not_in_test(self):
        review = json.loads((self.directory / "review.json").read_text(encoding="utf-8"))
        seen = set(review["dev_only"]) | set(review["subjects"])
        for name, field in (("cloze.jsonl", "subject"), ("prompts.jsonl", None)):
            for line in (self.directory / name).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                subject = row[field] if field else row["source"]["title"]
                if row["split"] == "test":
                    self.assertNotIn(subject, seen)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class LockedTestSetV2Tests(unittest.TestCase):
    """configs/wiki-eval-v2-test: a further test set, built with every subject of v1 left out."""

    directory = Path(__file__).resolve().parents[1] / "configs" / "wiki-eval-v2-test"
    v1 = directory.parent / "wiki-eval-v1"

    def setUp(self):
        self.summary = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        self.cloze = read_jsonl(self.directory / "cloze.jsonl")
        self.prompts = read_jsonl(self.directory / "prompts.jsonl")

    def digest(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_files_match_the_recorded_hashes(self):
        for name, digest in self.summary["outputs_sha256"].items():
            self.assertEqual(self.digest(self.directory / name), digest, name)
        self.assertEqual(
            self.digest(self.directory / "review.json"),
            self.summary["inputs_sha256"]["configs/wiki-eval-v2-test/review.json"],
        )
        exposure = json.loads((self.directory / "exposure-v4.json").read_text(encoding="utf-8"))
        self.assertEqual(exposure["inputs_sha256"], self.summary["outputs_sha256"])
        self.assertEqual(set(exposure["cloze"]), {row["id"] for row in self.cloze})
        self.assertEqual(set(exposure["prompts"]), {row["id"] for row in self.prompts})

    def test_everything_is_test_and_no_subject_of_v1_returns(self):
        self.assertTrue(self.summary["all_test"])
        self.assertEqual({row["split"] for row in (*self.cloze, *self.prompts)}, {"test"})
        v1_review = json.loads((self.v1 / "review.json").read_text(encoding="utf-8"))
        v1_subjects = (
            {row["subject"] for row in read_jsonl(self.v1 / "cloze.jsonl")}
            | {row["source"]["title"] for row in read_jsonl(self.v1 / "prompts.jsonl")}
            | set(v1_review["subjects"])
            | set(v1_review["dev_only"])
        )
        review = json.loads((self.directory / "review.json").read_text(encoding="utf-8"))
        self.assertEqual(set(review), {"subjects"})
        self.assertLessEqual(v1_subjects, set(review["subjects"]))
        subjects = [row["subject"] for row in self.cloze] + [row["source"]["title"] for row in self.prompts]
        self.assertEqual(len(subjects), len(set(subjects)))
        self.assertFalse(set(subjects) & set(review["subjects"]))

    def test_blocks_hold_each_answer_once(self):
        blocks = {}
        for row in self.cloze:
            blocks.setdefault(row["block"], []).append(row)
            self.assertEqual(row["candidates"][row["answer_index"]], row["answer"])
        for name, rows in blocks.items():
            answers = [row["answer"] for row in rows]
            self.assertEqual(len(answers), len(set(answers)), name)
            for row in rows:
                self.assertEqual(sorted(row["candidates"]), sorted(answers), name)


class LockedTestSetV3Tests(LockedTestSetV2Tests):
    """configs/wiki-eval-v3-test: a third test set, with every subject of v1 and v2 left out."""

    directory = Path(__file__).resolve().parents[1] / "configs" / "wiki-eval-v3-test"
    v2 = directory.parent / "wiki-eval-v2-test"

    def test_files_match_the_recorded_hashes(self):
        for name, digest in self.summary["outputs_sha256"].items():
            self.assertEqual(self.digest(self.directory / name), digest, name)
        self.assertEqual(
            self.digest(self.directory / "review.json"),
            self.summary["inputs_sha256"]["configs/wiki-eval-v3-test/review.json"],
        )
        self.assertEqual(
            json.loads((self.directory / "prompt-halves.json").read_text(encoding="utf-8"))["prompts_sha256"],
            self.summary["outputs_sha256"]["prompts.jsonl"],
        )

    def test_no_subject_of_v2_returns(self):
        review = json.loads((self.directory / "review.json").read_text(encoding="utf-8"))
        v2_subjects = (
            {row["subject"] for row in read_jsonl(self.v2 / "cloze.jsonl")}
            | {row["source"]["title"] for row in read_jsonl(self.v2 / "prompts.jsonl")}
            | set(json.loads((self.v2 / "review.json").read_text(encoding="utf-8"))["subjects"])
        )
        self.assertLessEqual(v2_subjects, set(review["subjects"]))

    def test_prompt_halves_follow_the_rule(self):
        halves = json.loads((self.directory / "prompt-halves.json").read_text(encoding="utf-8"))
        salt = "wiki-eval-v3-test-halves"
        self.assertIn(salt, halves["rule"])
        expected = {"A": [], "B": []}
        for group in sorted({row["group"] for row in self.prompts}):
            rows = sorted(
                (row for row in self.prompts if row["group"] == group),
                key=lambda row: hashlib.sha256(f"{salt}:{row['id']}".encode()).hexdigest(),
            )
            expected["A"] += [row["id"] for row in rows[: len(rows) // 2]]
            expected["B"] += [row["id"] for row in rows[len(rows) // 2 :]]
        self.assertEqual({key: halves[key] for key in "AB"}, expected)
        self.assertEqual(len(halves["A"]), 60)
        self.assertFalse(set(halves["A"]) & set(halves["B"]))


if __name__ == "__main__":
    unittest.main()

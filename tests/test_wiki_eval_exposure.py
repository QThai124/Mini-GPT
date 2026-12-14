"""Exposure counts of an evaluation set against a training split."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata
import unittest

from scripts.analysis.wiki_eval_exposure import exposure, targets

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "wiki_eval_exposure.py"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cloze = [
            {
                "id": "c1",
                "subject": "Huế",
                "answer": " Việt Nam",
                "source": {"article_id": "10", "sentence": "Huế là một thành phố của Việt Nam."},
            },
            {
                "id": "c2",
                "subject": "Lyon",
                "answer": " Pháp",
                "source": {"article_id": "20", "sentence": "Lyon là một thành phố của Pháp."},
            },
        ]
        self.prompts = [
            {"id": "p1", "source": {"article_id": "30", "title": "Sông Hồng", "sentence": "Sông Hồng là một con sông."}}
        ]
        # The source sentence of c1 is stored decomposed (NFD) and must still match.
        self.train = [
            {"id": 10, "text": unicodedata.normalize("NFD", "Huế là một thành phố của Việt Nam. Còn nữa.")},
            {"id": "11", "text": "Một bài nhắc Huế và Lyon, không có đáp án."},
            {"id": "12", "text": "Sông Hồng chảy qua Hà Nội."},
        ]
        write_jsonl(self.root / "cloze.jsonl", self.cloze)
        write_jsonl(self.root / "prompts.jsonl", self.prompts)
        write_jsonl(self.root / "train.jsonl", self.train)

    def test_counts_article_subject_answer_and_sentence(self):
        counts, articles, _ = exposure(targets(self.cloze, self.prompts), self.root / "train.jsonl")
        self.assertEqual(articles, 3)
        self.assertEqual(
            counts[("cloze", "c1")],
            {"article_in_train": True, "subject_articles": 2, "subject_and_answer_articles": 1, "source_sentence": 1},
        )
        self.assertEqual(
            counts[("cloze", "c2")],
            {"article_in_train": False, "subject_articles": 1, "subject_and_answer_articles": 0, "source_sentence": 0},
        )
        self.assertEqual(
            counts[("prompts", "p1")], {"article_in_train": False, "subject_articles": 1, "source_sentence": 0}
        )

    def test_command_records_inputs_and_refuses_to_overwrite(self):
        out = self.root / "exposure.json"
        command = [
            sys.executable,
            "-I",
            str(SCRIPT),
            "--set",
            str(self.root),
            "--train",
            str(self.root / "train.jsonl"),
            "--label",
            "train.jsonl",
            "--out",
            str(out),
        ]
        subprocess.run(command, check=True, capture_output=True)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["train"]["label"], "train.jsonl")
        self.assertEqual(report["train"]["articles"], 3)
        self.assertEqual(set(report["cloze"]), {"c1", "c2"})
        self.assertEqual(report["rows_exposed"]["cloze"], {"article_in_train": 1, "source_sentence": 1})
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()

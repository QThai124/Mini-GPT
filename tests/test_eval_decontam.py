"""Training text loses every paragraph that holds a sentence of the evaluation set."""

import json
from pathlib import Path
import tempfile
import unicodedata
import unittest

from data.eval_decontam import Matcher, clean_article, load_eval, run

SENTENCE = "Abraham Lincoln (12 tháng 2 năm 1809 – 15 tháng 4 năm 1865) là một chính khách và luật sư người Mỹ."


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class DecontaminationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.eval = self.root / "eval"
        self.eval.mkdir()
        source = {"article_id": "25821", "title": "Abraham Lincoln", "url": "u", "sentence": SENTENCE}
        write_jsonl(self.eval / "cloze.jsonl", [{"id": "nationality-1", "split": "test", "source": source}])
        write_jsonl(
            self.eval / "prompts.jsonl",
            [
                {
                    "id": "person-1",
                    "split": "dev",
                    "source": {
                        "article_id": "7",
                        "title": "Hà Nội",
                        "url": "u",
                        "sentence": "Hà Nội là thủ đô của nước Việt Nam.",
                    },
                }
            ],
        )
        sentences, self.sources = load_eval(self.eval)
        self.match = Matcher(sentences)

    def test_sentence_matches_through_spacing_case_and_brackets(self):
        decomposed = unicodedata.normalize("NFD", SENTENCE.replace(" là", "  là"))
        self.assertEqual(self.match(decomposed), {"nationality-1"})
        self.assertEqual(
            self.match("ABRAHAM LINCOLN (sinh 1809) là một chính khách và luật sư người Mỹ. Ông..."), {"nationality-1"}
        )
        self.assertEqual(self.match("Abraham Lincoln là tổng thống thứ 16 của Hoa Kỳ."), set())
        self.assertEqual(self.match("Hà Nội (Thăng Long) là thủ đô của nước Việt Nam."), {"person-1"})
        # A bracket-free form too short to be specific is not a key.
        short = Matcher({"Xã A (thuộc huyện B, tỉnh C, ở phía bắc của vùng) là một xã.": ["commune-1"]})
        self.assertEqual(short("Xã A là một xã."), set())
        self.assertEqual(short("Xã A (thuộc huyện B, tỉnh C, ở phía bắc của vùng) là một xã. Dân số..."), {"commune-1"})

    def test_only_matching_paragraphs_are_removed(self):
        article = {"id": "1", "title": "Tổng thống Hoa Kỳ", "text": f"Mở đầu.\n{SENTENCE} Thêm.\nKết."}
        cleaned, record = clean_article(article, self.match, self.sources, False)
        self.assertEqual(cleaned["text"], "Mở đầu.\nKết.")
        self.assertEqual(
            record["paragraphs"], [{"paragraph": 1, "chars": len(SENTENCE) + 6, "items": ["nationality-1"]}]
        )
        untouched = {"id": "2", "title": "Khác", "text": "Không liên quan."}
        self.assertEqual(clean_article(untouched, self.match, self.sources, False), (untouched, None))
        alone = {"id": "3", "title": "Chỉ một câu", "text": SENTENCE}
        self.assertEqual(clean_article(alone, self.match, self.sources, False)[0], None)
        source = {"id": "25821", "title": "Abraham Lincoln", "text": "Đoạn khác."}
        self.assertEqual(clean_article(source, self.match, self.sources, True)[1]["reason"], "source_article")
        self.assertIsNotNone(clean_article(source, self.match, self.sources, False)[0])

    def test_run_writes_new_files_and_counts(self):
        articles = self.root / "train.jsonl"
        write_jsonl(
            articles,
            [{"id": "1", "title": "A", "text": f"{SENTENCE}\nGiữ."}, {"id": "2", "title": "B", "text": "Giữ nguyên."}],
        )
        output = self.root / "clean.jsonl"
        report = run(self.eval, articles, output)
        self.assertEqual((report["articles_in"], report["articles_out"], report["articles_changed"]), (2, 2, 1))
        self.assertEqual(report["eval_items_matched"], 1)
        self.assertEqual(
            [json.loads(l)["text"] for l in output.read_text(encoding="utf-8").splitlines()], ["Giữ.", "Giữ nguyên."]
        )
        with self.assertRaises(FileExistsError):
            run(self.eval, articles, output)
        dry = run(self.eval, articles, None)
        self.assertIsNone(dry["output_sha256"])


if __name__ == "__main__":
    unittest.main()

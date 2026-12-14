"""Choosing held-out lead sections per topic group."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.analysis.build_wiki_core_val import evaluation_subjects, select, used_articles


def item(article_id, title, kind):
    return {"article_id": article_id, "title": title, "kind": kind, "url": "u", "sentence": f"{title} là {kind}."}


class CoreValTests(unittest.TestCase):
    def test_used_articles_keep_only_wikipedia_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {"id": "11", "title": "A", "text": "."},
                        {"id": "wiki-12-1", "article_id": "12", "source": "wikimedia/wikipedia"},
                        {"id": "n-1", "article_id": "13", "source": "tmnam20/Vietnamese-News"},
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(used_articles(path), {"11", "12"})

    def test_evaluation_subjects_cover_both_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cloze.jsonl").write_text(
                json.dumps({"subject": "Lincoln", "source": {"article_id": 1, "title": "Abraham Lincoln"}}) + "\n",
                encoding="utf-8",
            )
            (root / "prompts.jsonl").write_text(
                json.dumps({"source": {"article_id": "2", "title": "Sông Hồng"}}) + "\n", encoding="utf-8"
            )
            titles, ids = evaluation_subjects(root)
        self.assertEqual(titles, {"Lincoln", "Abraham Lincoln", "Sông Hồng"})
        self.assertEqual(ids, {"1", "2"})

    def test_select_skips_used_evaluated_and_dropped_articles(self):
        groups = {name: [] for name in ("person", "city", "country", "science", "history", "culture")}
        groups["city"] = [
            item(1, "Thành A", "thành phố"),
            item(2, "Thủ đô B", "thủ đô"),
            item(3, "Thành C", "thành phố"),
            item(4, "Thủ đô D", "thủ đô"),
            item(5, "Thành E", "thành phố"),
            item(6, "Thành F", "thành phố"),
        ]
        groups["culture"] = [item(1, "Thành A", "tổ chức"), item(7, "Lễ G", "lễ hội")]
        popularity = {
            "Thành A": 90,
            "Thủ đô B": 80,
            "Thành C": 70,
            "Thủ đô D": 60,
            "Thành E": 50,
            "Thành F": 40,
            "Lễ G": 5,
        }
        chosen = select(
            groups, popularity, per_group=3, skip_ids={"3"}, skip_titles={"Thủ đô B"}, drop={"Thành E": "wrong group"}
        )
        # Round-robin over kinds in popularity order; an article is used in one group only.
        self.assertEqual([g["title"] for g in chosen["city"]], ["Thành A", "Thủ đô D", "Thành F"])
        self.assertEqual([g["title"] for g in chosen["culture"]], ["Lễ G"])
        self.assertEqual(chosen["person"], [])


if __name__ == "__main__":
    unittest.main()

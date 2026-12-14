"""Inventory rows and totals for planning a Wikipedia training mix."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from data.wiki_inventory import describe, read_database, stub_type, summarize


class InventoryTests(unittest.TestCase):
    def test_stub_type_reads_the_first_sentence(self):
        self.assertEqual(stub_type("Aus là một loài bướm thuộc họ Noctuidae. Nó là một xã."), "species")
        self.assertEqual(stub_type("Đông Sơn là một xã thuộc huyện Tam Đảo."), "commune")
        self.assertEqual(stub_type("Mùa thu là một bộ phim truyền hình Hàn Quốc."), "film")
        self.assertEqual(stub_type("Huế là một thành phố. Đây từng là kinh đô."), "city")
        self.assertIsNone(stub_type("Sao Thổ là hành tinh thứ sáu. Nó có vành đai là một loài đá."))

    def test_rows_and_summary(self):
        used = {"v3": {"1"}}
        rows = [
            describe({"id": 1, "title": "A", "text": "A là một loài cá."}, used),
            describe({"id": 2, "title": "B", "text": "B là một thành phố ở Việt Nam."}, used),
            describe({"id": 3, "title": "C", "text": "C là nhà văn người Pháp, viết nhiều tiểu thuyết."}, used),
        ]
        self.assertEqual(
            rows[0], {"id": "1", "title": "A", "chars": 17, "stub": "species", "vietnam": False, "used": ["v3"]}
        )
        self.assertTrue(rows[1]["vietnam"])
        summary = summarize(rows)
        self.assertEqual(summary["all"]["articles"], 3)
        self.assertEqual(summary["unused"]["articles"], 2)
        self.assertEqual(summary["unused_without_stub"]["articles"], 2)
        self.assertEqual(summary["stub_types"]["species"]["unused"]["articles"], 0)
        self.assertAlmostEqual(summary["stub_char_share"], 17 / sum(r["chars"] for r in rows))
        self.assertEqual(summary["used"]["v3"]["articles"], 1)

    def test_database_passages_are_joined_per_article(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "k.sqlite"
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("CREATE TABLE passages_content (id INTEGER PRIMARY KEY, c0, c1, c2, c3, c4, c5)")
                connection.executemany(
                    "INSERT INTO passages_content VALUES (?, ?, ?, 'u', ?, '', '')",
                    [(1, "7", "Bảy", "Đoạn một."), (2, "7", "Bảy", "Đoạn hai."), (3, "8", "Tám", "Một đoạn.")],
                )
                connection.commit()
            articles = list(read_database(path))
        self.assertEqual(
            articles,
            [
                {"id": "7", "title": "Bảy", "text": "Đoạn một.\nĐoạn hai."},
                {"id": "8", "title": "Tám", "text": "Một đoạn."},
            ],
        )


if __name__ == "__main__":
    unittest.main()

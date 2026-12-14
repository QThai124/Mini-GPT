"""The name store beside a reference index: Wikipedia's redirects and the opening of short articles."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from inference.grounding import Grounding
from inference.retrieval import ReferenceSearch, title_openers
from scripts.build_name_store import build as build_store
from scripts.build_reference_index import build
from scripts.prepare_short_articles import judge

URL = "https://vi.wikipedia.org/wiki/"
FILL = " Đoạn dữ liệu kiểm thử này đủ dài để được lập chỉ mục và giữ nguyên nội dung nguồn."
ARTICLES = [
    ("1", "Hồ Chí Minh", "Hồ Chí Minh là một nhà cách mạng và chính khách người Việt Nam."),
    ("2", "Nam (định hướng)", "Nam có thể là một trong các nghĩa được liệt kê ở trang này."),
    ("3", "Việt Nam", "Việt Nam là một quốc gia nằm ở cực Đông của bán đảo Đông Dương."),
    ("4", "Erich Honecker", "Erich Honecker là một chính khách người Đức."),
    ("5", "Erich von Manstein", "Erich von Manstein là một thống chế người Đức."),
    ("6", "Erich Kästner", "Erich Kästner là một nhà văn người Đức."),
    ("7", "Paris", "Paris là thủ đô của nước Pháp."),
]
# source title, target page id, target title, section
REDIRECTS = [
    ("Bác Hồ", "1", "Hồ Chí Minh", ""),
    ("Nguyễn Ái Quốc", "1", "Hồ Chí Minh", "Tên gọi"),
    ("Ông Cụ", "1", "Hồ Chí Minh", ""),
    ("Ông cụ", "3", "Việt Nam", ""),
    ("VN", "3", "Việt Nam", ""),
    ("Miền Nam", "2", "Nam (định hướng)", ""),
    ("Sông Hồng", "99", "Sông Hồng (sông)", ""),
    ("Honecker", "4", "Erich Honecker", ""),
    ("Paris", "3", "Việt Nam", ""),
    ("Thành phố Lavrinhas", "50", "Lavrinhas", ""),
]
SHORT = [
    ("50", "Lavrinhas", "Lavrinhas là một đô thị thuộc bang São Paulo, Brasil."),
    ("51", "Erich", "Erich là một tên riêng của nam giới trong tiếng Đức."),
    ("52", "Ia", "Ia là một chi nhện trong họ Salticidae."),
    ("53", "Ia Pa", "Ia Pa là một huyện thuộc tỉnh Gia Lai, Việt Nam."),
    ("54", "GMMTV", "GMMTV là một công ty giải trí của Thái Lan."),
    ("55", "Tân Lập", "Tân Lập là một xã thuộc huyện Đan Phượng, thành phố Hà Nội."),
    ("56", "Tân lập", "Tân lập là một thôn trong dữ liệu kiểm thử."),
]


def write_sources(root, articles=ARTICLES, short=SHORT):
    """(corpus, redirect table, short articles) written under ``root``."""
    corpus, redirects, openings = root / "articles.jsonl", root / "redirects.tsv", root / "short.jsonl"
    corpus.write_text(
        "".join(
            json.dumps({"id": i, "title": t, "url": URL + t.replace(" ", "_"), "text": body + FILL}, ensure_ascii=False)
            + "\n"
            for i, t, body in articles
        ),
        encoding="utf-8",
    )
    redirects.write_text("".join("\t".join(row) + "\n" for row in REDIRECTS), encoding="utf-8", newline="\n")
    openings.write_text(
        "".join(
            json.dumps({"id": i, "title": t, "url": URL + t.replace(" ", "_"), "text": body}, ensure_ascii=False) + "\n"
            for i, t, body in short
        ),
        encoding="utf-8",
    )
    return corpus, redirects, openings


class NameStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.sources = write_sources(cls.root)
        build([cls.sources[0]], cls.root / "plain")
        build([cls.sources[0]], cls.root / "index")
        cls.meta = build_store(cls.root / "index", *cls.sources[1:])
        cls.search = ReferenceSearch(cls.root / "index")

    def test_store_is_recorded_in_the_index(self):
        self.assertEqual((self.meta["redirects"], self.meta["short_articles"]), (len(REDIRECTS), len(SHORT)))
        recorded = json.loads((self.root / "index/index.json").read_text(encoding="utf-8"))["names"]
        self.assertEqual(recorded, self.meta)
        self.assertEqual([source["file"] for source in recorded["sources"]], ["redirects.tsv", "short.jsonl"])

    def test_redirect_to_an_article_of_the_index(self):
        self.assertEqual(self.search.lookup("Bác Hồ"), ("1", "redirect"))
        self.assertEqual(self.search.lookup("bác hồ"), ("1", "redirect"))  # case is ignored
        found = self.search.article("Bác Hồ")
        self.assertEqual((found["title"], found["match"]), ("Hồ Chí Minh", "redirect"))
        self.assertEqual(found["excerpt"], ARTICLES[0][2] + FILL)

    def test_accents_are_ignored_only_in_text_typed_without_them(self):
        self.assertEqual(self.search.lookup("Bac Ho"), ("1", "redirect"))
        self.assertEqual(self.search.lookup("Bac Ho", accented=True), (None, None))

    def test_capitals_meet_only_capitals(self):
        self.assertEqual(self.search.lookup("VN"), ("3", "redirect"))
        self.assertEqual(self.search.lookup("Vn"), (None, None))

    def test_redirects_that_decide_nothing(self):
        for name in (
            "Nguyễn Ái Quốc",  # leads to a section of an article
            "Miền Nam",  # leads to a disambiguation page
            "Sông Hồng",
        ):  # leads to a page that is neither in the index nor a short article
            with self.subTest(name=name):
                self.assertEqual(self.search.lookup(name), (None, None))
                self.assertIsNone(self.search.article(name))

    def test_redirects_that_disagree_decide_nothing(self):
        self.assertEqual(self.search.lookup("Ông Cụ"), ("1", "redirect"))  # as written
        self.assertEqual(self.search.lookup("Ông cụ"), ("3", "redirect"))
        self.assertEqual(self.search.lookup("ông cụ"), (None, None))  # the two lead to different articles

    def test_an_exact_title_stays(self):
        self.assertEqual(self.search.lookup("Paris"), ("7", "title"))  # though "Paris" is also a redirect here

    def test_a_redirect_settles_a_short_name(self):
        self.assertEqual(self.search.indexed("Honecker"), (None, None))  # one title ends in it, hardly mentioned
        self.assertEqual(self.search.lookup("Honecker"), ("4", "redirect"))

    def test_short_article_by_its_title(self):
        self.assertEqual(self.search.lookup("Lavrinhas"), ("50", "short article"))
        found = self.search.article("lavrinhas")
        self.assertEqual(
            found,
            {
                "article_id": "50",
                "title": "Lavrinhas",
                "url": URL + "Lavrinhas",
                "excerpt": SHORT[0][2],
                "match": "short article",
            },
        )
        self.assertEqual(self.search.lookup("Ia Pa"), ("53", "short article"))

    def test_one_word_names_a_short_article_cannot_safely_answer(self):
        store = self.search.store
        self.assertEqual(
            [store.refused(name) for name in ("Erich", "Ia", "GMMTV", "Lavrinhas", "Ia Pa")],
            ["given name", "short", "capitals", None, None],
        )
        for name in ("Erich", "Ia", "GMMTV"):
            with self.subTest(name=name):
                self.assertEqual(self.search.lookup(name), (None, None))

    def test_two_short_articles_with_one_name_decide_nothing(self):
        self.assertEqual(self.search.lookup("Tân Lập"), (None, None))

    def test_redirect_to_a_short_article(self):
        self.assertEqual(self.search.lookup("Thành phố Lavrinhas"), ("50", "redirect to a short article"))
        self.assertEqual(self.search.article("Thành phố Lavrinhas")["excerpt"], SHORT[0][2])

    def test_grounding_reads_the_short_article(self):
        source = Grounding(search=self.search).source("Lavrinhas là")
        self.assertEqual(
            (source["subject"], source["title"], source["match"], source["excerpt"]),
            ("Lavrinhas", "Lavrinhas", "short article", SHORT[0][2]),
        )

    def test_index_without_a_store_is_unchanged(self):
        plain = ReferenceSearch(self.root / "plain")
        self.assertIsNone(plain.store)
        self.assertEqual(plain.lookup("Bác Hồ"), (None, None))
        self.assertEqual(plain.lookup("Lavrinhas"), (None, None))
        self.assertEqual(plain.lookup("Paris"), ("7", "title"))
        for name in ("Hồ Chí Minh", "Honecker", "Viet Nam", "Erich"):
            with self.subTest(name=name):
                self.assertEqual(plain.lookup(name), self.search.indexed(name))

    def test_title_openers(self):
        self.assertEqual(
            title_openers(
                ["Erich Honecker", "Erich von Manstein", "Erich Kästner (nhà văn)", "Huân chương Lenin", "Paris"]
            ),
            {"erich": 3},
        )


class NameStoreFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_modified_store_is_rejected(self):
        corpus, redirects, short = write_sources(self.root)
        build([corpus], self.root / "index")
        build_store(self.root / "index", redirects, short)
        with (self.root / "index/names.sqlite").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "Name store checksum"):
            ReferenceSearch(self.root / "index")

    def test_store_outside_the_index_folder_is_rejected(self):
        corpus, redirects, short = write_sources(self.root)
        build([corpus], self.root / "index")
        build_store(self.root / "index", redirects, short)
        shutil.move(self.root / "index/names.sqlite", self.root / "names.sqlite")
        path = self.root / "index/index.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["names"]["file"] = "../names.sqlite"
        path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "name store path"):
            ReferenceSearch(self.root / "index")

    def test_builder_refuses_a_second_store_and_articles_the_index_holds(self):
        corpus, redirects, short = write_sources(self.root)
        build([corpus], self.root / "index")
        build_store(self.root / "index", redirects, short)
        with self.assertRaisesRegex(ValueError, "already has a name store"):
            build_store(self.root / "index", redirects, short)
        _, _, held = write_sources(self.root, short=[*SHORT, ("7", "Paris", "Paris là thủ đô của nước Pháp.")])
        build([corpus], self.root / "other")
        with self.assertRaisesRegex(ValueError, "already holds article 7"):
            build_store(self.root / "other", redirects, held)
        self.assertFalse((self.root / "other/names.sqlite").exists())
        self.assertNotIn("names", json.loads((self.root / "other/index.json").read_text(encoding="utf-8")))


class ShortArticleRuleTests(unittest.TestCase):
    def kind(self, title, text):
        return judge(("9", title, URL + "x", text))

    def test_opening_that_says_what_the_subject_is(self):
        text = "Lavrinhas là một đô thị thuộc bang São Paulo, Brasil."
        kind, row = self.kind("Lavrinhas", text)
        self.assertEqual(
            (kind, row), ("kept, under 500", {"id": "9", "title": "Lavrinhas", "url": URL + "x", "text": text})
        )

    def test_pages_left_out(self):
        self.assertEqual(
            self.kind("Tân Lập (định hướng)", "Tân Lập là một xã thuộc huyện Đan Phượng, Hà Nội."),
            ("disambiguation", None),
        )
        self.assertEqual(
            self.kind("Tân Lập", "Tân Lập có thể là một trong số các địa danh Việt Nam sau đây."),
            ("disambiguation", None),
        )
        self.assertEqual(
            self.kind("Năm 1900", "Các sự kiện xảy ra trong năm này được ghi ở những trang khác."),
            ("no definition", None),
        )
        self.assertEqual(self.kind("Lavrinhas", "Lavrinhas, Brasil"), ("no whole-sentence opening", None))


if __name__ == "__main__":
    unittest.main()

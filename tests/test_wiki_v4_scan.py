import unittest

from data.wiki_v4_scan import (
    article_keys,
    base_title,
    counted_text,
    describe,
    mentions,
    name_tables,
    popularity_targets,
)

PARAGRAPH = (
    "Thành phố này nằm bên bờ một con sông lớn, có lịch sử hơn một nghìn năm, là trung tâm chính trị, "
    "văn hóa và giáo dục của cả vùng, với nhiều di tích, đền chùa, trường học và chợ truyền thống."
)


def article(article_id, title, paragraphs):
    return {
        "id": article_id,
        "url": f"https://vi.wikipedia.org/wiki/{article_id}",
        "title": title,
        "text": "\n\n".join(paragraphs),
    }


def long_article(article_id, title, first=PARAGRAPH):
    return article(article_id, title, [first] + [f"Đoạn {i}. " + PARAGRAPH for i in range(1, 9)])


class DescribeTests(unittest.TestCase):
    def test_statuses(self):
        held = long_article("1", "Hà Nội")
        protected_ids, protected_keys = {"1"}, article_keys(held["text"], held["title"])
        used = {"v3": {"3"}}
        entry, text = describe(held, used, protected_ids, protected_keys)
        self.assertEqual((entry["status"], text), ("held_out", None))
        near = long_article("2", "Huế")  # shares paragraphs with the held-out article
        self.assertEqual(describe(near, used, protected_ids, protected_keys)[0]["status"], "near_held_out")
        other = long_article("3", "Đà Nẵng", first="Đà Nẵng là một thành phố ven biển. " + PARAGRAPH[::-1])
        other["text"] = "\n\n".join(f"Phần {i} riêng của Đà Nẵng: " + PARAGRAPH[::-1] for i in range(9))
        self.assertEqual(describe(other, used, protected_ids, protected_keys)[0]["status"], "used")
        other["id"] = "4"
        entry, candidate = describe(other, used, protected_ids, protected_keys)
        self.assertEqual(entry["status"], "candidate")
        self.assertEqual(candidate["id"], "4")
        short = article("5", "Ngắn", ["Một câu ngắn."])
        self.assertEqual(describe(short, used, set(), set())[0]["status"], "filtered")


class NameTests(unittest.TestCase):
    def test_bare_names_and_ambiguity(self):
        self.assertEqual(base_title("Paris (thần thoại)"), "Paris")
        dump = [
            "Paris",
            "Paris (thần thoại)",
            "Lý Huyền Bá (nhà thơ)",
            "Chiến tranh Việt Nam",
            "X Y (phim)",
            "X Y (album)",
            "Liên kết (toán học)",
            "Chú (nước)",
        ]
        candidates = [
            ("1", "Paris"),
            ("2", "Paris (thần thoại)"),
            ("3", "Lý Huyền Bá (nhà thơ)"),
            ("4", "Chiến tranh Việt Nam"),
            ("5", "X Y (phim)"),
            ("6", "X Y (album)"),
            ("7", "Liên kết (toán học)"),
            ("8", "Chú (nước)"),
        ]
        runs, phrases, ambiguous = name_tables(candidates, dump)
        self.assertEqual(runs, {"Paris": "1", "Lý Huyền Bá": "3"})
        self.assertEqual(phrases, {"Chiến tranh Việt Nam": "4", "chiến tranh Việt Nam": "4"})
        self.assertEqual(ambiguous, {"2", "5", "6", "7", "8"})

    def test_counted_text(self):
        stub = "Oncideres etiolata là một loài bọ cánh cứng trong họ Cerambycidae. Loài này có ở Pháp và Đức."
        self.assertEqual(counted_text(stub), "")
        text = "Liên kết ngoài\nHà Nội là thủ đô của Việt Nam, một thành phố có lịch sử hơn nghìn năm."
        self.assertEqual(counted_text(text), text.splitlines()[1])

    def test_mentions(self):
        runs = {"Bình Dương": "1", "Hà Nội": "2"}
        phrases = {"Chiến tranh Việt Nam": "3", "chiến tranh Việt Nam": "3"}
        text = "Ông sinh ở Thái Bình Dương, sống tại Hà Nội và tham gia cuộc chiến tranh Việt Nam."
        self.assertEqual(mentions(text, runs, phrases, [3, 4]), {"2", "3"})

    def test_popularity_targets(self):
        inventory = [
            {"id": "1", "title": "Hà Nội", "status": "used"},
            {"id": "2", "title": "Huế", "status": "candidate"},
            {"id": "3", "title": "Ngắn", "status": "filtered"},
        ]
        titles, targets, missing = popularity_targets(iter(inventory))
        self.assertEqual((titles, targets, missing), (["Hà Nội", "Huế", "Ngắn"], [("2", "Huế")], set()))
        titles, targets, missing = popularity_targets(iter(inventory), {"1", "2", "9"})
        self.assertEqual((targets, missing), ([("1", "Hà Nội"), ("2", "Huế")], {"9"}))


if __name__ == "__main__":
    unittest.main()

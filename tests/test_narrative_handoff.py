import unittest

from data.build_narrative_corpus import anchors, keys, select
from data.narrative_intake import article_windows, normalize_source, sha


def candidate(number, title, text):
    return dict(id=f"wiki-{number}", article_id=str(number), title=title, text=text,
                text_sha256=sha(text.encode()), raw_sha256=sha(text.encode()),
                url=f"https://vi.wikipedia.org/?curid={number}", source="wikimedia/wikipedia")


class NarrativeIntakeTests(unittest.TestCase):
    def test_identical_31_words_survive_shift(self):
        middle = [f"từ{i}" for i in range(31)]
        self.assertTrue(anchors(["khác"] * 7 + middle) & anchors(middle + ["cuối"] * 9))
        self.assertFalse(anchors(middle[:30]))

    def test_exclude_linked_family_and_keep_separate_event(self):
        rows = [candidate(51784, "Truyện dân gian", "Chuyện gặp gỡ đầu tiên."),
                candidate(2397637, "Phim chuyển thể", "Một phiên bản khác."),
                candidate(3, "Hành trình khác", "Một chuyến đi khác hẳn.")]
        selected, review = select(rows, {"51784"}, set(), set(), set(), {})
        self.assertEqual([r["id"] for r in selected], ["wiki-3"])
        self.assertEqual(review[1]["decision"], "linked_to_excluded_article")

    def test_distinct_wikipedia_pages_can_have_the_same_base_name(self):
        rows = [candidate(1, "Thăng Long", "Bài về lịch sử kinh thành."),
                candidate(2, "Thăng Long (nhạc sĩ)", "Người nhạc sĩ bước ra sân khấu.")]
        selected, _ = select(rows, {"1"}, set(), set(), set(), {})
        self.assertEqual([row["id"] for row in selected], ["wiki-2"])

    def test_protect_prompts_at_word_boundaries(self):
        rows = [candidate(1, "Một", "Trời xanh mãi."), candidate(2, "Hai", "Ở giữa trời xa.")]
        selected, _ = select(rows, set(), set(), set(), {" trời xa "}, {})
        self.assertEqual([r["id"] for r in selected], ["wiki-1"])
        selected, _ = select(rows, set(), set(), keys(rows[0]), set(), {})
        self.assertEqual([r["id"] for r in selected], ["wiki-2"])

    def test_offsets_match_and_references_do_not_leak(self):
        first = ("Sáng hôm ấy, người phụ trách nhà ga dẫn các bạn nhỏ đi qua khu vườn, "
                 "chỉ cho cả lớp cách quan sát những đàn chim vừa trở về sau chuyến bay dài. "
                 "Khi trời hửng nắng, mọi người ngồi lại ghi những điều đã thấy lên tấm bảng cạnh cửa sổ. ")
        second = ("Cuối buổi chiều, cô giáo tập hợp những trang ghi chép của cả lớp và kể lại hành trình "
                  "trước khi chuyến xe cuối cùng trong ngày rời sân trường về khu phố bên sông.")
        text = "Giới thiệu\nTiểu sử\n" + first + second + "\nTham khảo\n" + first + second
        result = article_windows({"text": text})
        self.assertEqual(len(result), 1)
        _, start, end, body = result[0]
        self.assertEqual(normalize_source(text)[start:end], body)
        self.assertNotIn("Tham khảo", body)

"""Passages beyond the stored paragraphs and prompts written without a passage: a sentence of the opening shown,
a sentence from the body of the article or from a related article, a name after a word for its kind, a name
several pages share, a prompt typed without accents, an opening phrase of two words, a lone capitalized word,
and the settings of free writing."""

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from inference.defaults import FREE_BEAM, app_settings, free_settings, sentence_settings
from inference.grounding import SEPARATOR, Grounding
from inference.passage_choice import stands_alone
from inference.retrieval import ReferenceSearch, defined_as, kind_and_name
from scripts.build_reference_index import build
from tests.test_prompt_boundary import fixture

ARTICLES = [
    (
        "1",
        "Thành Mẫu",
        [
            "Thành Mẫu là thủ phủ và là thành phố lớn nhất của vùng đồng bằng phía nam, nằm bên bờ sông Mẫu. "
            "Thành Mẫu nằm ở phía đông của vùng, cách biển khoảng ba mươi cây số theo đường chim bay.",
            "Khí hậu ở đây ôn hòa quanh năm và có hai mùa mưa nắng rõ rệt trong mỗi năm.",
        ],
    ),
    (
        "2",
        "Lê Văn Thử",
        ["Lê Văn Thử là một nhà toán học người Việt Nam, nổi tiếng với các công trình về lý thuyết số và hình học."],
    ),
    (
        "3",
        "Hiện tượng Thành Mẫu trôi",
        [
            "Hiện tượng Thành Mẫu trôi là sự dịch chuyển chậm của nền đất thành phố về phía biển qua nhiều thế kỷ.",
            "Thành Mẫu trôi về phía đông khoảng hai xăng-ti-mét mỗi năm theo các phép đo gần đây nhất.",
        ],
    ),
    (
        "4",
        "Bến Thử",
        ["Bến Thử là một thị trấn ven biển thuộc vùng đồng bằng phía nam, có cảng cá lớn và nhiều làng chài lâu đời."],
    ),
    (
        "5",
        "Gò Mẫu (huyện)",
        ["Gò Mẫu là một huyện miền núi nằm ở phía tây của vùng, có nhiều rừng thông và các đồi chè trải dài."],
    ),
    (
        "6",
        "Gò Mẫu",
        ["Gò Mẫu là một ngọn đồi thấp nằm giữa cánh đồng lúa, nơi có một ngôi đền cổ được xây từ thời xa xưa."],
    ),
    (
        "7",
        "Sao Thử (ngôn ngữ lập trình)",
        ["Sao Thử là một ngôn ngữ lập trình bậc cao dùng cho nhiều mục đích, ra mắt lần đầu vào cuối thế kỷ trước."],
    ),
    (
        "8",
        "Sao Thử (phim)",
        ["Sao Thử là một bộ phim tài liệu ngắn kể về những người thợ làm muối ở một làng ven biển miền Trung."],
    ),
    (
        "9",
        "Xuân Thử (xã)",
        ["Xuân Thử là một xã miền núi nằm ở phía tây của một huyện, có nhiều đồi chè và rừng trồng lấy gỗ."],
    ),
    (
        "10",
        "Xuân Thử (phường)",
        ["Xuân Thử là một phường nằm ở trung tâm của một thị xã, có chợ lớn và nhiều tuyến phố buôn bán."],
    ),
    (
        "11",
        "Sông Cả Thử",
        [
            "Sông Cả Thử là một con sông dài chảy qua bốn tỉnh của vùng đồng bằng trước khi đổ ra biển lớn.",
            "Năm 1930, một trận lụt lớn làm vỡ nhiều đoạn đê dọc hai bờ sông và cuốn trôi hàng trăm ngôi nhà.",
        ],
    ),
    (
        "12",
        "Làng Thử Nhỏ",
        [
            "Làng Thử Nhỏ là một làng chài lâu đời nằm ở cửa sông, có khoảng ba trăm nóc nhà nằm sát mép nước.",
            "Năm 1930, ngôi đình này bị cháy mất một nửa trong một trận hỏa hoạn lớn vào cuối mùa khô.",
            "Năm 1930, dân làng dựng một ngôi đình mới bằng gỗ lim ở ngay đầu bến thuyền của làng mình.",
        ],
    ),
    (
        "13",
        "Lavrin",
        [
            "Lavrin là một thành phố cảng nằm ở cửa sông lớn, nổi tiếng với nghề đóng tàu gỗ có từ nhiều thế kỷ trước.",
            "Lavrin có ba cây cầu bắc qua sông và một bến phà cũ vẫn còn hoạt động. Người dân ở Lavrin sống bằng nghề "
            "cá. Từ trung tâm Lavrin có đường sắt chạy về phía bắc. Cảng của Lavrin đón tàu lớn quanh năm. Ngôi trường "
            "đầu tiên ở Lavrin được mở từ rất sớm. Chợ của Lavrin họp vào mỗi buổi sáng.",
        ],
    ),
]
BODY = [
    ("1", 0, "name", "Thành Mẫu có nhiều di tích cổ nằm rải rác trong khu phố này."),
    ("1", 1, "name", "Thành Mẫu có khoảng hai trăm nghìn dân sống trong mười hai phường nội thành."),
    ("1", 2, "name", "Thành Mẫu cũng là nơi đặt trụ sở của ba trường đại học lớn nhất vùng đồng bằng."),
    ("2", 0, "short", "Thử sinh ra trong một gia đình nhà giáo tại một làng nhỏ ven sông vào mùa xuân."),
]
LENGTHS = {"7": 30000, "8": 900, "9": 25000, "10": 12000, "11": 900, "12": 50000}
SENSES = [
    ("sao thử", 0, "7", "Sao Thử (ngôn ngữ lập trình)", 30000, "base"),
    ("sao thử", 1, "8", "Sao Thử (phim)", 900, "base"),
    ("xuân thử", 0, "9", "Xuân Thử (xã)", 25000, "base"),
    ("xuân thử", 1, "10", "Xuân Thử (phường)", 12000, "base"),
]


def index(root, *, deep=True):
    """A reference index of ARTICLES under ``root``; with ``deep`` also its deep store (BODY, LENGTHS, SENSES)."""
    root.mkdir(parents=True, exist_ok=True)
    corpus = root / "data.jsonl"
    corpus.write_text(
        "".join(
            json.dumps(
                {"id": i, "title": title, "url": "https://vi.wikipedia.org/wiki/T" + i, "text": "\n".join(paragraphs)},
                ensure_ascii=False,
            )
            + "\n"
            for i, title, paragraphs in ARTICLES
        ),
        encoding="utf-8",
    )
    build([corpus], root / "index")
    if deep:
        store = root / "index" / "deep.sqlite"
        connection = sqlite3.connect(store)
        connection.executescript(
            "CREATE TABLE deep (article_id TEXT, place INTEGER, kind TEXT, sentence TEXT, "
            "PRIMARY KEY (article_id, place)) WITHOUT ROWID;"
            "CREATE TABLE lengths (article_id TEXT PRIMARY KEY, characters INTEGER) WITHOUT ROWID;"
            "CREATE TABLE senses (written TEXT, rank INTEGER, article_id TEXT, title TEXT, characters INTEGER, "
            "how TEXT, PRIMARY KEY (written, rank)) WITHOUT ROWID;"
        )
        connection.executemany("INSERT INTO deep VALUES (?,?,?,?)", BODY)
        connection.executemany("INSERT INTO lengths VALUES (?,?)", LENGTHS.items())
        connection.executemany("INSERT INTO senses VALUES (?,?,?,?,?,?)", SENSES)
        connection.commit()
        connection.close()
        meta = root / "index" / "index.json"
        record = json.loads(meta.read_text(encoding="utf-8"))
        record["deep"] = {"file": store.name, "sha256": hashlib.sha256(store.read_bytes()).hexdigest()}
        meta.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return ReferenceSearch(root / "index")


class RecordingEngine:
    def __init__(self, tokenizer):
        self.tokenizer, self.calls = tokenizer, []

    def complete(self, prompt, config, *, cancel_event=None, context=None):
        self.calls.append((prompt, context, config))
        return {"prompt": prompt, "text": prompt + " x", "continuation": " x"}


class IndexCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.search = index(Path(cls.temporary.name) / "deep")
        cls.plain = index(Path(cls.temporary.name) / "plain", deep=False)
        cls.tokenizer = fixture()
        cls.grounding = Grounding(search=cls.search, words=True)
        cls.without = Grounding(search=cls.plain, words=True)

    @classmethod
    def tearDownClass(cls):
        del cls.grounding, cls.without, cls.search, cls.plain

    def passage(self, prompt, grounding=None, budget=900):
        context, record = (grounding or self.grounding).context(prompt, self.tokenizer, budget)
        return (context and context.removesuffix(SEPARATOR)), record


class ArticleSentenceTests(IndexCase):
    def test_a_sentence_of_the_opening_shown_alone(self):
        opening = ARTICLES[0][2][0]
        passage, record = self.passage("Thành Mẫu nằm")
        self.assertEqual(passage, opening.split(". ")[1])
        self.assertEqual(record["sentence"], {"paragraph": 0, "sentence": 1, "rewritten": False, "shown": True})
        # After the bare "là" the opening stays whole.
        passage, record = self.passage("Thành Mẫu là")
        self.assertEqual(passage, opening)
        self.assertNotIn("sentence", record)

    def test_a_sentence_from_the_body_of_the_article(self):
        passage, record = self.passage("Thành Mẫu có")
        self.assertEqual(passage, BODY[1][3])  # the first one ends in "khu phố này": it leans on what came before
        self.assertEqual(record["sentence"], {"body": 1, "rewritten": False})
        self.assertEqual(record["title"], "Thành Mẫu")
        self.assertTrue(self.grounding.info["body_sentences"])
        # Without a deep store the opening stays.
        passage, record = self.passage("Thành Mẫu có", self.without)
        self.assertEqual(passage, ARTICLES[0][2][0])
        self.assertNotIn("sentence", record)
        self.assertFalse(self.without.info["body_sentences"])

    def test_a_sentence_that_opens_with_the_short_name(self):
        passage, record = self.passage("Lê Văn Thử sinh")
        self.assertEqual(
            passage, "Lê Văn Thử sinh ra trong một gia đình nhà giáo tại một làng nhỏ ven sông vào mùa xuân."
        )
        self.assertEqual(record["sentence"], {"body": 0, "rewritten": True})
        self.assertNotIn("sentence", self.passage("Lê Văn Thử mất")[1])

    def test_words_before_the_copula_do_not_reach_into_the_body(self):
        # "Thành Mẫu cũng là" has a sentence in the body; the prompt is read without the word, with the opening.
        passage, record = self.passage("Thành Mẫu cũng là")
        self.assertEqual((passage, record["read_as"]), (ARTICLES[0][2][0], "Thành Mẫu là"))
        self.assertNotIn("sentence", record)

    def test_words_that_lean_on_an_earlier_sentence(self):
        self.assertTrue(stands_alone("Thành Mẫu có khoảng hai trăm nghìn dân.", 3))
        self.assertFalse(stands_alone("Thành Mẫu có nhiều di tích trong khu phố này.", 3))
        self.assertFalse(stands_alone("Thành Mẫu vì thế không có cảng biển.", 2))
        self.assertTrue(stands_alone("Năm đó, Thành Mẫu có cảng biển.", 2))  # only the words from ``start`` on count
        self.assertTrue(stands_alone("Thành Mẫu trước đây có ba cảng, gần đây chỉ còn một.", 2))
        self.assertFalse(stands_alone("Thành Mẫu có ba cảng ở gần đây.", 2) and stands_alone("Từ đây có ba cảng.", 0))

    def test_a_sentence_of_an_article_whose_title_holds_the_name(self):
        for prompt in ("Thành Mẫu trôi về", "Thành Mẫu trôi"):
            with self.subTest(prompt=prompt):
                passage, record = self.passage(prompt)
                self.assertEqual(passage, ARTICLES[2][2][1])
                self.assertEqual(
                    (record["title"], record["article_id"], record["subject"]),
                    ("Hiện tượng Thành Mẫu trôi", "3", "Thành Mẫu"),
                )
                self.assertEqual(record["subject_article"], {"article_id": "1", "title": "Thành Mẫu"})
                self.assertEqual(record["sentence"]["other"]["article_id"], "3")
        # After "là" the subject's own opening stays, whatever other articles say.
        self.assertNotIn("sentence", self.passage("Thành Mẫu là sự dịch chuyển")[1])


class NameTests(IndexCase):
    def test_a_word_for_the_kind_and_the_name_after_it(self):
        self.assertEqual(kind_and_name("Thành phố Hà Nội"), ("thành phố", "Hà Nội"))
        self.assertEqual(kind_and_name("sông Hồng"), ("sông", "Hồng"))
        self.assertIsNone(kind_and_name("Thành phố lớn"))
        self.assertIsNone(kind_and_name("Hà Nội"))
        opening = "Hà Nội (chữ Hán: 河內) là thủ đô, thành phố trực thuộc trung ương của Việt Nam. Tỉnh cũ đã mất."
        self.assertTrue(defined_as(opening, "thành phố"))
        self.assertFalse(defined_as(opening, "tỉnh"))
        self.assertFalse(defined_as("Hà Nội, thủ đô của Việt Nam.", "thành phố"))

    def test_a_name_typed_after_a_word_for_its_kind(self):
        self.assertEqual(self.search.lookup("Thị trấn Bến Thử"), ("4", "kind before the name"))
        self.assertEqual(self.search.lookup("Tỉnh Bến Thử"), (None, None))  # the article does not say it is one
        self.assertEqual(self.search.lookup("Huyện Gò Mẫu"), ("5", "kind before the name"))  # "Gò Mẫu (huyện)"
        self.assertEqual(self.search.lookup("Gò Mẫu"), ("6", "title"))
        self.assertEqual(self.search.lookup("Thi tran Ben Thu", accented=False), (None, None))
        passage, record = self.passage("Thị trấn Bến Thử là")
        self.assertEqual(
            (passage, record["title"], record["match"]), (ARTICLES[3][2][0], "Bến Thử", "kind before the name")
        )
        self.assertEqual(self.passage("Tỉnh Bến Thử là"), (None, None))

    def test_a_name_that_several_pages_share(self):
        # The rule is off unless asked for: without it the name has no article.
        self.assertEqual(self.search.lookup("Sao Thử"), (None, None))
        self.assertEqual(self.passage("Sao Thử là"), (None, None))
        self.assertEqual(self.search.meaning("Sao Thử"), "7")  # 30,000 characters against 900
        self.search.SHARED_NAMES = True
        self.addCleanup(lambda: delattr(self.search, "SHARED_NAMES"))
        self.assertEqual(self.search.lookup("Sao Thử"), ("7", "best-known meaning"))
        self.assertEqual(self.search.lookup("Xuân Thử"), (None, None))  # 25,000 against 12,000: no clear meaning
        self.assertEqual(self.plain.lookup("Sao Thử"), (None, None))
        passage, record = self.passage("Sao Thử là")
        self.assertEqual(
            (passage, record["title"], record["match"]),
            (ARTICLES[6][2][0], "Sao Thử (ngôn ngữ lập trình)", "best-known meaning"),
        )
        self.assertEqual(self.passage("Xuân Thử là một"), (None, None))
        self.assertEqual(
            (self.search.page_length("12"), self.search.page_length("none"), self.plain.page_length("12")),
            (50000, 0, None),
        )

    def test_a_shared_name_without_an_article_is_reported_with_its_pages(self):
        self.assertEqual(self.search.namesakes("Sao Thử"), ["Sao Thử (ngôn ngữ lập trình)", "Sao Thử (phim)"])
        self.assertEqual(self.search.namesakes("Xuân Thử"), ["Xuân Thử (xã)", "Xuân Thử (phường)"])  # longest first
        self.assertEqual(self.plain.namesakes("Xuân Thử"), ["Xuân Thử (phường)", "Xuân Thử (xã)"])  # by title
        self.assertEqual(self.search.namesakes("Xuân Thử", limit=1), ["Xuân Thử (xã)"])
        self.assertEqual((self.search.namesakes("Thành Mẫu"), self.search.namesakes("Không Có")), ([], []))
        engine = RecordingEngine(self.tokenizer)
        config = app_settings(1024, max_new_tokens=8)
        grounding = self.grounding.complete(engine, "Sao Thử là", config)["grounding"]
        self.assertEqual(
            (grounding["source"], grounding["shared_name"]),
            (None, {"name": "Sao Thử", "titles": ["Sao Thử (ngôn ngữ lập trình)", "Sao Thử (phim)"]}),
        )
        self.assertNotIn("shared_name", self.grounding.complete(engine, "Thành Mẫu là", config)["grounding"])
        self.assertNotIn("shared_name", self.grounding.complete(engine, "Ngày xửa ngày xưa có", config)["grounding"])

    def test_a_prompt_typed_without_accents_is_read_as_the_article_spells_it(self):
        opening = ARTICLES[0][2][0]
        for prompt, spelled in (("Thanh Mau la", "Thành Mẫu là"), ("Thanh Mau la thu phu", "Thành Mẫu là thủ phủ")):
            with self.subTest(prompt=prompt):
                passage, record = self.passage(prompt)
                self.assertEqual((passage, record["read_as"], record["subject"]), (opening, spelled, "Thanh Mau"))
                self.assertNotIn("sentence", record)
        # The defining sentence does not go on with "mot": the prompt is read as typed.
        passage, record = self.passage("Thanh Mau la mot")
        self.assertEqual(passage, opening)
        self.assertNotIn("read_as", record)
        # Without "la": the article's own sentence with the same letters gives the spelling and is the passage.
        passage, record = self.passage("Thanh Mau nam")
        self.assertEqual((passage, record["read_as"]), (opening.split(". ")[1], "Thành Mẫu nằm"))
        self.assertTrue(record["sentence"]["shown"])
        passage, record = self.passage("Thanh Mau co")
        self.assertEqual((passage, record["read_as"]), (BODY[1][3], "Thành Mẫu có"))
        # Typed with accents nothing is respelled.
        self.assertNotIn("read_as", self.passage("Thành Mẫu là")[1])

    def test_the_text_goes_on_from_the_prompt_as_typed(self):
        engine = RecordingEngine(self.tokenizer)
        config = app_settings(1024, max_new_tokens=8)
        result = self.grounding.complete(engine, "Thanh Mau la ", config)
        self.assertEqual(engine.calls[-1], ("Thành Mẫu là ", ARTICLES[0][2][0] + SEPARATOR, config))
        self.assertEqual((result["prompt"], result["text"]), ("Thanh Mau la ", "Thanh Mau la  x"))
        result = self.grounding.complete(engine, "Thanh Mau nam", config)
        self.assertEqual(engine.calls[-1][0], "Thành Mẫu nằm")
        self.assertEqual(engine.calls[-1][2], sentence_settings(config))
        self.assertEqual(result["text"], "Thanh Mau nam x")


class OpeningPhraseTests(IndexCase):
    def test_two_words_closed_by_a_comma(self):
        # Only a sentence that opens a paragraph and stands alone; the one of the longest article first.
        passage, record = self.passage("Năm 1930,")
        self.assertEqual(passage, ARTICLES[11][2][2])
        self.assertEqual(
            (record["title"], record["match"], record["subject"]), ("Làng Thử Nhỏ", "sentence opening", None)
        )
        self.assertEqual(self.passage("Năm 1930,", self.without)[0], ARTICLES[10][2][1])  # lengths unknown: the first
        self.assertEqual(self.passage("Năm 1930"), (None, None))
        self.assertEqual(self.passage("Năm 1931,"), (None, None))

    def test_a_lone_capitalized_word_with_a_sentence_of_its_article(self):
        passage, record = self.passage("Lavrin có")
        self.assertEqual(passage, "Lavrin có ba cây cầu bắc qua sông và một bến phà cũ vẫn còn hoạt động.")
        self.assertEqual((record["subject"], record["title"], record["match"]), ("Lavrin", "Lavrin", "title"))
        self.assertEqual(record["sentence"], {"paragraph": 1, "sentence": 0, "rewritten": False})
        # No sentence of the article goes on so: the word is not read as a subject and nothing is shown.
        self.assertEqual(self.passage("Lavrin bay"), (None, None))
        self.assertEqual(self.passage("Lavrin có", Grounding(search=self.search)), (None, None))
        # A word the index does not write as a name ("Năm" opens sentences) is no subject.
        self.assertEqual(self.passage("Năm có"), (None, None))


class FreeWritingTests(IndexCase):
    def test_settings(self):
        config = app_settings(256)
        self.assertEqual(config.beam_width, 0)
        self.assertEqual(free_settings(config).beam_width, FREE_BEAM)

    def test_a_prompt_without_a_passage_is_written_by_beam_search(self):
        engine = RecordingEngine(self.tokenizer)
        config = app_settings(1024, max_new_tokens=8)
        result = self.grounding.complete(engine, "Ngày xửa ngày xưa có", config)
        self.assertEqual(engine.calls[-1], ("Ngày xửa ngày xưa có", None, free_settings(config)))
        self.assertIsNone(result["grounding"]["source"])
        self.grounding.complete(engine, "Thành Mẫu là", config)
        self.assertEqual(engine.calls[-1][2], config)


if __name__ == "__main__":
    unittest.main()

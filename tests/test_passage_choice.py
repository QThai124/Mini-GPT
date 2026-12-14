"""One sentence of the index as the passage: a sentence of the subject's article, or a stored sentence that
opens with the whole prompt."""

import json
from pathlib import Path
import tempfile
import unittest

from evaluate.generation import GenerationConfig
from inference.defaults import SENTENCE_FOLLOW, app_settings, free_settings, sentence_settings
from inference.grounding import SEPARATOR, Grounding
from inference.passage_choice import (
    aligned,
    cut_short,
    definition_rest,
    head_noun,
    referring_subject,
    stored_sentences,
    tail_of,
)
from inference.retrieval import ReferenceSearch
from scripts.build_reference_index import build
from tests.test_prompt_boundary import fixture

ARTICLES = [
    (
        "1",
        "Sông Thử",
        [
            "Sông Thử là một con sông ở miền Trung, chảy qua ba tỉnh trước khi đổ ra biển ở cửa Đại.",
            "Sông Thử có chiều dài 205 km và có 14 phụ lưu lớn nhỏ. Sông Thử bắt nguồn từ núi Ngọc ở độ cao 2.000 m. "
            "Con sông này chảy theo hướng tây bắc sang đông nam qua nhiều thác ghềnh.",
            "Trên sông có nhiều nhà máy thủy điện. Nó cung cấp nước cho cả một vùng đồng bằng rộng lớn.",
        ],
    ),
    (
        "2",
        "Trần Văn Mẫu",
        [
            "Trần Văn Mẫu là một nhà giáo người Việt Nam, từng dạy học nhiều năm tại một trường làng ở miền Bắc.",
            "Ông sinh năm 1901 tại một làng nhỏ ven sông trong một gia đình nhà nho nghèo. Cha của ông là Trần Văn Cả. "
            "Ông mất năm 1920 khi còn rất trẻ vì một trận dịch lớn.",
            "Năm 1925, Trần Văn Mẫu mở trường dạy học tại quê nhà cho con em trong làng theo học. Ông dạy cùng với G. "
            "Văn Thành trong nhiều năm liền tại trường này.",
        ],
    ),
    (
        "3",
        "Chim di cư",
        [
            "Chim di cư là các loài chim bay theo mùa giữa nơi sinh sản và nơi trú đông qua những quãng đường dài.",
            "Vào mùa đông, nhiều loài chim bay về phương nam để tìm thức ăn và nơi trú ẩn ấm áp hơn.",
            "Có khoảng bốn nghìn loài chim di cư. Vào mùa đông, nhiều loài chim khác ở lại và đổi thức ăn của mình.",
        ],
    ),
    (
        "4",
        "Vào mùa đông, nhiều loài hoa vẫn nở",
        [
            "Vào mùa đông, nhiều loài hoa vẫn nở là một tập thơ gồm năm mươi bài viết về vùng núi phía bắc trong ba năm.",
            "Vào mùa đông, nhiều loài hoa trên núi nở sớm hơn thường lệ vì thời tiết ấm lên từng năm một.",
        ],
    ),
    (
        "5",
        "Xuân Sơn (xã)",
        ["Xuân Sơn là một xã miền núi nằm ở phía tây của một huyện, có nhiều đồi chè và rừng trồng lấy gỗ."],
    ),
    (
        "6",
        "Xuân Sơn (phường)",
        [
            "Xuân Sơn là một phường nằm ở trung tâm của một thị xã, có chợ lớn và nhiều tuyến phố buôn bán.",
            "Xuân Sơn là tên gọi của nhiều nơi the name of which is the same and nhiều nơi khác nữa trong vùng.",
        ],
    ),
]


def index(root):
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
    return ReferenceSearch(root / "index")


class HelperTests(unittest.TestCase):
    def test_a_sentence_cut_at_an_initial_or_a_title(self):
        self.assertTrue(cut_short("Ông dạy cùng với G."))
        self.assertTrue(cut_short("Luận án do GS."))
        self.assertTrue(cut_short("Anh khởi đầu sự nghiệp cùng với Nkana F.C."))
        self.assertFalse(cut_short("Ông sống ở Thái Lan."))
        self.assertFalse(cut_short("Máy chạy Windows XP."))

    def test_words_after_the_subject(self):
        self.assertEqual(tail_of("Sông Thử có chiều", "Sông Thử"), ["có", "chiều"])
        self.assertEqual(tail_of("sông thử là", "Sông Thử"), ["là"])
        self.assertIsNone(tail_of("Con sông Thử có", "Sông Thử"))

    def test_definition_and_its_head_noun(self):
        _, rest = definition_rest("Sông Thử", "Sông Thử (dài 205 km) là một con sông ở miền Trung.")
        self.assertEqual(rest, " một con sông ở miền Trung.")
        self.assertEqual(head_noun(rest), "con sông")
        self.assertIsNone(definition_rest("Sông Thử", "Sông Thử từng là ranh giới của hai nước.")[1])
        self.assertEqual(definition_rest("Sông Thử", "Dòng Thử là một con sông."), (None, None))

    def test_a_pronoun_or_head_noun_in_subject_place(self):
        self.assertEqual(referring_subject("Ông sinh năm 1901.", None), "sinh năm 1901.")
        self.assertIsNone(referring_subject("Họ gặp nhau vào năm 1892.", None))  # several people
        self.assertIsNone(referring_subject("Ông nội của ông là quan.", None))
        self.assertEqual(referring_subject("Con sông này chảy về đông.", "con sông"), "chảy về đông.")
        self.assertEqual(referring_subject("Con sông có ba nhánh.", "con sông"), "có ba nhánh.")
        self.assertIsNone(referring_subject("Con sông lớn nhất vùng là sông Cái.", "con sông"))

    def test_a_sentence_written_as_the_prompt_writes_its_opening(self):
        self.assertEqual(
            aligned("Vào mùa đông, nhiều loài chim bay đi.", "vào mùa đông,  nhiều loài"),
            "vào mùa đông,  nhiều loài chim bay đi.",
        )


class SentenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.search = index(Path(cls.temporary.name))
        cls.search.LEAST = 1
        cls.tokenizer = fixture()
        cls.grounding = Grounding(search=cls.search)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def passage(self, prompt, budget=900):
        context, record = self.grounding.context(prompt, self.tokenizer, budget)
        return (context and context.removesuffix(SEPARATOR)), record

    def test_a_sentence_of_the_article_that_goes_on_with_the_prompt(self):
        passage, record = self.passage("Sông Thử có")
        self.assertEqual(passage, "Sông Thử có chiều dài 205 km và có 14 phụ lưu lớn nhỏ.")
        self.assertEqual(
            (record["title"], record["sentence"]), ("Sông Thử", {"paragraph": 1, "sentence": 0, "rewritten": False})
        )
        passage, record = self.passage("Sông Thử bắt nguồn")
        self.assertEqual(passage, "Sông Thử bắt nguồn từ núi Ngọc ở độ cao 2.000 m.")

    def test_the_opening_stays_when_it_answers_or_nothing_does(self):
        opening = ARTICLES[0][2][0]
        for prompt in ("Sông Thử là", "Sông Thử là một con sông", "Sông Thử", "Sông Thử nổi tiếng"):
            with self.subTest(prompt=prompt):
                passage, record = self.passage(prompt)
                self.assertEqual(passage, opening)
                self.assertNotIn("sentence", record)

    def test_a_head_noun_or_pronoun_is_written_as_the_subject(self):
        passage, record = self.passage("Sông Thử chảy theo")
        self.assertEqual(passage, "Sông Thử chảy theo hướng tây bắc sang đông nam qua nhiều thác ghềnh.")
        self.assertTrue(record["sentence"]["rewritten"])
        passage, _ = self.passage("Trần Văn Mẫu sinh")
        self.assertEqual(
            passage, "Trần Văn Mẫu sinh năm 1901 tại một làng nhỏ ven sông trong một gia đình nhà nho nghèo."
        )

    def test_a_pronoun_after_a_sentence_about_someone_else_is_not_the_subject(self):
        # "Cha của ông là Trần Văn Cả. Ông mất năm 1920 …": the father, not the subject.
        passage, record = self.passage("Trần Văn Mẫu mất")
        self.assertEqual(passage, ARTICLES[1][2][0])
        self.assertNotIn("sentence", record)
        # "Nó cung cấp nước …" follows "Trên sông có …", which does not open with the subject.
        self.assertNotIn("sentence", self.passage("Sông Thử cung cấp")[1])

    def test_the_subject_after_a_comma_and_a_sentence_cut_short(self):
        passage, _ = self.passage("Trần Văn Mẫu mở trường")
        self.assertEqual(
            passage, "Năm 1925, Trần Văn Mẫu mở trường dạy học tại quê nhà cho con em trong làng theo học."
        )
        # "Ông dạy cùng với G." is half a sentence.
        self.assertNotIn("sentence", self.passage("Trần Văn Mẫu dạy")[1])

    def test_a_sentence_that_does_not_fit_is_left(self):
        self.assertNotIn("sentence", self.passage("Trần Văn Mẫu sinh", budget=70)[1])

    def test_a_stored_sentence_for_a_prompt_without_an_article(self):
        passage, record = self.passage("Vào mùa đông, nhiều loài chim")
        self.assertEqual(
            passage, "Vào mùa đông, nhiều loài chim bay về phương nam để tìm thức ăn và nơi trú ẩn ấm áp hơn."
        )
        self.assertEqual(
            (record["title"], record["match"], record["subject"]), ("Chim di cư", "sentence opening", None)
        )
        self.assertEqual(record["sentence"], {"place": 1, "sentence": 0})
        # Upper and lower case alike; the comma must stand where the prompt has it.
        self.assertEqual(self.passage("vào mùa đông, nhiều loài chim")[0], passage)
        self.assertEqual(self.passage("Vào mùa đông nhiều loài chim"), (None, None))

    def test_order_of_stored_sentences(self):
        found = stored_sentences(self.search, "Vào mùa đông, nhiều loài")
        # First sentence of a paragraph before a sentence inside one; the title that goes on with the prompt's
        # words keeps its own article's sentences out.
        self.assertEqual([(title, rank[0]) for rank, _, _, title, *_ in found], [("Chim di cư", 1), ("Chim di cư", 2)])
        self.assertEqual(stored_sentences(self.search, "Vào mùa"), [])  # fewer than three words
        # The sentence must go on for at least three more words.
        self.assertEqual(
            len(
                stored_sentences(
                    self.search, "Vào mùa đông, nhiều loài chim bay về phương nam để tìm thức ăn và " "nơi trú ẩn"
                )
            ),
            1,
        )
        self.assertEqual(
            stored_sentences(
                self.search, "Vào mùa đông, nhiều loài chim bay về phương nam để tìm thức ăn và " "nơi trú ẩn ấm"
            ),
            [],
        )

    def test_no_stored_sentence_for_a_name_the_index_knows(self):
        # Two articles share the name: the lookup declines it, and no sentence stands in.
        self.assertIsNone(self.grounding.source("Xuân Sơn là một"))
        self.assertEqual(self.passage("Xuân Sơn là một"), (None, None))
        self.assertTrue(self.search.known_name("Xuân Sơn"))
        self.assertFalse(self.search.known_name("Xuân Thử"))

    def test_a_half_english_sentence_is_not_stored(self):
        self.assertEqual(stored_sentences(self.search, "Xuân Sơn là tên gọi"), [])

    def test_later_paragraphs_and_runs_of_words(self):
        self.assertEqual(self.search.later_passages("1", 8), ARTICLES[0][2][1:])
        self.assertEqual(self.search.later_passages("1", 1), ARTICLES[0][2][1:2])
        self.assertEqual(self.search.later_passages("5", 8), [])
        self.assertEqual(self.search.later_passages("none", 8), [])
        rows = self.search.passages_with("nhieu loai chim", 10)
        self.assertEqual({(article, row - first) for row, article, _, _, _, first in rows}, {("3", 1), ("3", 2)})

    def test_without_sentences_the_opening_or_nothing(self):
        plain = Grounding(search=self.search, sentences=False)
        context, record = plain.context("Sông Thử có", self.tokenizer, 900)
        self.assertEqual(context, ARTICLES[0][2][0] + SEPARATOR)
        self.assertNotIn("sentence", record)
        self.assertEqual(plain.context("Vào mùa đông, nhiều loài chim", self.tokenizer, 900), (None, None))
        self.assertEqual((self.grounding.info["sentence_passage"], plain.info["sentence_passage"]), (True, False))


class WordsBeforeCopulaTests(unittest.TestCase):
    """A subject followed by words before "là": a sentence of the article that has them, else the opening read
    with the prompt without them."""

    OPENING = (
        "Thành Thử là một thành phố ở miền Trung, nằm bên bờ sông Thử và có một cảng biển lớn. "
        "Thành Thử hiện là trung tâm kinh tế của cả vùng đồng bằng ven biển này."
    )
    LATER = (
        "Về lịch sử, Thành Thử cũng là kinh đô cũ của một vương quốc nhỏ tồn tại trong ba thế kỷ liền. "
        "Nhiều di tích của thời ấy vẫn còn trong khu phố cổ nằm sát bờ sông ở phía đông."
    )

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        corpus = root / "data.jsonl"
        corpus.write_text(
            json.dumps(
                {
                    "id": "1",
                    "title": "Thành Thử",
                    "url": "https://vi.wikipedia.org/wiki/T1",
                    "text": self.OPENING + "\n" + self.LATER,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        build([corpus], root / "index")
        self.search = ReferenceSearch(root / "index")
        self.tokenizer = fixture()
        self.grounding = Grounding(search=self.search, words=True)
        self.addCleanup(lambda: [delattr(self, name) for name in ("grounding", "search")])

    def record(self, prompt):
        context, record = self.grounding.context(prompt, self.tokenizer, 900)
        return context.removesuffix(SEPARATOR), record

    def test_a_sentence_of_the_opening_has_the_words(self):
        passage, record = self.record("Thành Thử hiện là")
        self.assertEqual(passage, "Thành Thử hiện là trung tâm kinh tế của cả vùng đồng bằng ven biển này.")
        self.assertEqual(record["sentence"], {"paragraph": 0, "sentence": 1, "rewritten": False})
        self.assertNotIn("read_as", record)

    def test_a_later_sentence_has_the_words(self):
        passage, record = self.record("Thành Thử cũng là")  # after "Về lịch sử,": the subject in subject place
        self.assertEqual(passage, self.LATER.split(". ")[0] + ".")
        self.assertIn("sentence", record)
        self.assertNotIn("read_as", record)

    def test_the_stored_sentence_of_another_article_is_not_asked_for(self):
        context, record = Grounding(search=self.search).context("Thành Thử hiện là", self.tokenizer, 900)
        self.assertEqual(record["match"], "sentence opening")  # without the rule: any stored sentence so opening
        self.assertEqual(self.record("Thành Thử hiện là")[1]["match"], "title")

    def test_no_sentence_has_the_words(self):
        passage, record = self.record("Thành Thử vẫn luôn là")
        self.assertEqual((passage, record["read_as"], record["subject"]), (self.OPENING, "Thành Thử là", "Thành Thử"))
        self.assertNotIn("sentence", record)
        without = Grounding(search=self.search)
        self.assertEqual(without.context("Thành Thử vẫn luôn là", self.tokenizer, 900), (None, None))


class RecordingEngine:
    def __init__(self, tokenizer):
        self.tokenizer, self.calls = tokenizer, []

    def complete(self, prompt, config, *, cancel_event=None, context=None):
        self.calls.append((context, config))
        return {"text": prompt + " x"}


class DecodingTests(unittest.TestCase):
    def test_sentence_settings(self):
        config = app_settings(256)
        held = sentence_settings(config)
        self.assertEqual((held.passage_follow, held.passage_follow_place), (SENTENCE_FOLLOW, True))
        self.assertEqual((config.passage_follow, config.passage_follow_place), (2.0, False))
        self.assertEqual(
            GenerationConfig(**{**held.__dict__, "passage_follow": 2.0, "passage_follow_place": False}), config
        )

    def test_a_sentence_passage_is_decoded_with_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            search = index(Path(temporary))
            grounding = Grounding(search=search)
            engine = RecordingEngine(fixture())
            config = app_settings(1024, max_new_tokens=8)
            found = grounding.complete(engine, "Sông Thử có", config)
            self.assertEqual(
                engine.calls[-1],
                ("Sông Thử có chiều dài 205 km và có 14 phụ lưu lớn nhỏ." + SEPARATOR, sentence_settings(config)),
            )
            self.assertIn("sentence", found["grounding"]["source"])
            grounding.complete(engine, "Vào mùa đông, nhiều loài chim", config)
            self.assertEqual(engine.calls[-1][1], sentence_settings(config))
            grounding.complete(engine, "Sông Thử là", config)
            self.assertEqual(engine.calls[-1], (ARTICLES[0][2][0] + SEPARATOR, config))
            grounding.complete(engine, "Ngày xửa ngày xưa có", config)
            self.assertEqual(engine.calls[-1], (None, free_settings(config)))  # no passage: beam search
            del search, grounding


if __name__ == "__main__":
    unittest.main()

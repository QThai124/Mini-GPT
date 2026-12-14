"""A subject read from the leading words of a prompt without "là" (``Grounding.titled``), its text kept only as
a copy of the article's passage that goes on from the prompt (``kept_copy``), and a new text that does not end
before it holds a word."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from evaluate.generation import GenerationConfig, generate
from evaluate.utf8 import byte_level_tokens
from inference.defaults import LEADING_TITLES, app_grounding, app_settings, free_settings
from inference.grounding import SEPARATOR, Grounding, copied_whole, kept_copy, leading_titles, own_day
from inference.retrieval import ReferenceSearch
from scripts.build_reference_index import build
from tests.test_beam_search import SPECIAL, StopModel
from tests.test_prompt_boundary import fixture

OPENING = (
    "Cá thử xanh là một loài cá lớn sống ở vùng biển lạnh phía nam, có thân dài và lớp da màu xanh xám. "
    "Cá thử xanh ăn các loài tôm nhỏ và có thể lặn sâu hàng trăm mét để tìm mồi trong mùa đông."
)
PORT = "Morvan là một thành phố cảng nằm ở cửa sông lớn, nổi tiếng với nghề đóng tàu gỗ có từ nhiều thế kỷ trước."
ARTICLES = [
    ("1", "Cá thử xanh", [OPENING]),
    (
        "2",
        "Morvan",
        [
            PORT,
            "Người dân ở Morvan sống bằng nghề cá. Từ trung tâm Morvan có đường sắt chạy về phía bắc. Cảng của Morvan "
            "đón tàu lớn quanh năm. Ngôi trường đầu tiên ở Morvan được mở từ rất sớm. Chợ của Morvan họp vào mỗi sáng.",
        ],
    ),
]


class LeadingWordsTests(unittest.TestCase):
    def test_runs_that_may_be_a_title(self):
        self.assertEqual(
            leading_titles("Cá thử xanh có thể"), [("Cá thử xanh có", True), ("Cá thử xanh", True), ("Cá thử", True)]
        )
        self.assertEqual(leading_titles("Máy thử được"), [("Máy thử", True)])
        # After the run a capitalized word belongs to a name, and "của", "ở", "này" go on with a longer name;
        # "cho" opens a statement only as the first word of a verb.
        self.assertEqual(leading_titles("Cá thử Xanh có"), [("Cá thử Xanh", True), ("Cá thử", False)])
        self.assertEqual(leading_titles("Dạ thử của bò"), [("Dạ thử của", True), ("Dạ thử", False)])
        self.assertEqual(leading_titles("Chữ thử này được"), [("Chữ thử này", True), ("Chữ thử", False)])
        self.assertEqual(leading_titles("Máy thử cho phép"), [("Máy thử cho", True), ("Máy thử", True)])
        self.assertEqual(leading_titles("Máy thử cho trẻ"), [("Máy thử cho", True), ("Máy thử", False)])
        self.assertEqual(len(leading_titles("Một hai ba bốn năm sáu bảy tám chín")), 5)  # two to six words
        for prompt in (
            "Cá thử xanh là",
            "Ca thu xanh co the",
            "cá thử xanh có thể",
            "Cá thử",
            "Cá thử, xanh có thể",
            "Con mèo nhà tôi rất thích",
            "Cá thử xanh hôm nay có",
        ):
            self.assertEqual(leading_titles(prompt), [], prompt)

    def test_the_writers_own_day(self):
        for prompt in (
            "Con mèo nhà tôi rất thích",
            "Mùa xuân năm ấy, cả làng",
            "Cà phê sáng nay hơi",
            "Bóng đá chiều nay bị hoãn vì",
        ):
            self.assertTrue(own_day(prompt), prompt)
        for prompt in ("Anh có nhiều thành phố lớn", "Cá thử xanh có thể", "Tôi"):
            self.assertFalse(own_day(prompt), prompt)

    def test_a_text_copied_whole(self):
        passage = "Cá thử xanh là một loài cá lớn sống ở vùng biển lạnh phía nam, có thân dài."
        self.assertTrue(copied_whole(" sống ở vùng biển lạnh phía nam.", passage))
        self.assertTrue(copied_whole(" là một loài cá lớn, có thân dài.", passage))  # two runs of the passage
        self.assertTrue(copied_whole(" Sống ở vùng biển lạnh", passage))  # capitals and marks aside
        self.assertFalse(copied_whole(" sống ở vùng biển ấm phía nam.", passage))  # a word of the model's own
        self.assertFalse(copied_whole(" là một loài cá lớn, có thân.", passage))  # two words are no run
        # Runs may overlap: "một hai ba bốn" and "ba bốn sáu" stand in the passage.
        self.assertTrue(copied_whole("một hai ba bốn sáu", "một hai ba bốn năm ba bốn sáu"))
        self.assertFalse(copied_whole("một hai ba bốn bảy", "một hai ba bốn năm ba bốn sáu"))
        # A text of one or two words is one run.
        self.assertTrue(copied_whole(" phía nam.", passage))
        self.assertFalse(copied_whole(" phía bắc.", passage))
        self.assertFalse(copied_whole(" nam phía", passage))
        for text in ("", " .", "\n\n"):
            self.assertFalse(copied_whole(text, passage), repr(text))

    def test_a_copy_that_is_kept(self):
        passage = "Cá thử xanh là một loài cá lớn sống ở vùng biển lạnh phía nam, có thân dài."
        self.assertTrue(kept_copy(" ở vùng biển lạnh phía nam.", passage, "sống"))
        self.assertTrue(kept_copy(" vùng biển lạnh.", passage, "lớn sống ở"))
        self.assertTrue(kept_copy(" Ở vùng biển lạnh", passage, "Sống,"))  # capitals and marks aside
        self.assertFalse(kept_copy(" ở vùng biển ấm.", passage, "sống"))
        # After the prompt's other words the article's definition would be said of something else.
        self.assertTrue(copied_whole(" là một loài cá lớn.", passage))
        self.assertFalse(kept_copy(" là một loài cá lớn.", passage, "xanh"))
        # The passage has to go on from the prompt's own words into the text: all of them, right before it.
        self.assertTrue(copied_whole(" sống ở vùng biển lạnh phía nam.", passage))
        self.assertFalse(kept_copy(" sống ở vùng biển lạnh phía nam.", passage, "thường"))
        self.assertFalse(kept_copy(" ở vùng biển lạnh phía nam.", passage, "nhỏ sống"))
        self.assertFalse(kept_copy(" vùng biển lạnh phía nam.", passage, "sống"))
        # A text of one word: the prompt's words and that word.
        self.assertTrue(kept_copy(" dài.", passage, "có thân"))
        self.assertFalse(kept_copy(" dài.", passage, "có lưng"))


class Writer:
    """Writes ``copy`` after a prompt read with a passage and " tự viết." after one read without."""

    def __init__(self, tokenizer, copy, stop="sentence_end"):
        self.tokenizer, self.copy, self.stop, self.calls = tokenizer, copy, stop, []

    def complete(self, prompt, config, *, cancel_event=None, context=None):
        self.calls.append((prompt, context, config))
        added = self.copy if context is not None else " tự viết."
        return {"prompt": prompt, "text": prompt + added, "continuation": added, "stop": self.stop}


class TitledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        root = Path(cls.temporary.name)
        corpus = root / "data.jsonl"
        corpus.write_text(
            "".join(
                json.dumps(
                    {
                        "id": i,
                        "title": title,
                        "url": "https://vi.wikipedia.org/wiki/T" + i,
                        "text": "\n".join(paragraphs),
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for i, title, paragraphs in ARTICLES
            ),
            encoding="utf-8",
        )
        cls.index = root / "index"
        build([corpus], cls.index)
        cls.search = ReferenceSearch(cls.index)
        cls.tokenizer = fixture()
        cls.grounding = Grounding(search=cls.search, words=True, titles=True)
        cls.config = app_settings(1024, max_new_tokens=8)

    @classmethod
    def tearDownClass(cls):
        del cls.grounding, cls.search

    def passage(self, prompt, grounding=None):
        context, record = (grounding or self.grounding).context(prompt, self.tokenizer, 900)
        return (context and context.removesuffix(SEPARATOR)), record

    def test_the_leading_words_are_a_title(self):
        passage, record = self.passage("Cá thử xanh thường")
        self.assertEqual(passage, OPENING)
        self.assertEqual(
            (record["subject"], record["title"], record["match"], record["found_by"]),
            ("Cá thử xanh", "Cá thử xanh", "leading title", "title"),
        )
        self.assertNotIn("sentence", record)
        # Not without the setting, for other words, for a prompt of the writer's own day or with a mark inside,
        # and not when the title is part of a longer name.
        self.assertEqual(self.passage("Cá thử xanh thường", Grounding(search=self.search, words=True)), (None, None))
        for prompt in (
            "Cá thử đỏ thường",
            "Cá thử xanh hôm nay thường",
            "Cá thử xanh, thường",
            "Cá thử xanh của vùng này",
            "Cá thử xanh ở biển thường",
        ):
            self.assertEqual(self.passage(prompt), (None, None), prompt)

    def test_a_stored_sentence_that_opens_with_the_prompt_comes_first(self):
        passage, record = self.passage("Cá thử xanh ăn")
        self.assertEqual(passage, OPENING.split(". ")[1])
        self.assertEqual(record["match"], "sentence opening")

    def test_one_leading_word_written_as_a_name(self):
        passage, record = self.passage("Morvan trải")
        self.assertEqual(passage, PORT)
        self.assertEqual(
            (record["subject"], record["title"], record["match"], record["found_by"]),
            ("Morvan", "Morvan", "leading name", "title"),
        )
        # "Cá" opens sentences as an ordinary word, after "Morvan" a name goes on or a word that opens no
        # statement, and a prompt typed without accents is not read so.
        for prompt in ("Cá trải", "Morvan Bay có", "Morvan của tôi", "Morvan ở phía", "Morvan bay"):
            self.assertEqual(self.passage(prompt), (None, None), prompt)

    def test_a_copy_of_the_article_is_kept(self):
        engine = Writer(self.tokenizer, " ở vùng biển lạnh phía nam.")
        result = self.grounding.complete(engine, "Cá thử xanh sống", self.config)
        self.assertEqual(result["text"], "Cá thử xanh sống ở vùng biển lạnh phía nam.")
        self.assertEqual(engine.calls, [("Cá thử xanh sống", OPENING + SEPARATOR, self.config)])
        grounding = result["grounding"]
        self.assertEqual(
            (grounding["source"]["title"], grounding["source"]["match"], grounding["subjects"]),
            ("Cá thử xanh", "leading title", ["Cá thử xanh"]),
        )
        self.assertTrue(grounding["leading_titles"])
        self.assertNotIn("leading_title_declined", grounding)

    def test_a_text_of_the_models_own_is_written_again_without_the_passage(self):
        engine = Writer(self.tokenizer, " sống ở vùng biển ấm phía bắc.")
        result = self.grounding.complete(engine, "Cá thử xanh thường", self.config)
        self.assertEqual(result["text"], "Cá thử xanh thường tự viết.")
        self.assertEqual(
            [call[1:] for call in engine.calls],
            [(OPENING + SEPARATOR, self.config), (None, free_settings(self.config))],
        )
        grounding = result["grounding"]
        self.assertEqual((grounding["source"], grounding["subjects"]), (None, []))
        self.assertEqual(
            grounding["leading_title_declined"],
            {
                "subject": "Cá thử xanh",
                "article_id": "1",
                "title": "Cá thử xanh",
                "match": "leading title",
                "found_by": "title",
            },
        )
        # The article's definition after the prompt's other words is not kept either, nor a copy that the
        # passage does not reach from the prompt's own words.
        for copy, prompt in (
            (" là một loài cá lớn sống ở vùng biển lạnh phía nam.", "Cá thử xanh thường"),
            (" sống ở vùng biển lạnh phía nam.", "Cá thử xanh thường"),
            (" ở vùng biển lạnh phía nam.", "Cá thử xanh nhỏ sống"),
        ):
            engine = Writer(self.tokenizer, copy)
            result = self.grounding.complete(engine, prompt, self.config)
            self.assertEqual((result["text"], len(engine.calls)), (prompt + " tự viết.", 2), (copy, prompt))

    def test_a_cancelled_text_is_returned_as_it_is(self):
        engine = Writer(self.tokenizer, " bay", stop="cancelled")
        result = self.grounding.complete(engine, "Cá thử xanh thường", self.config)
        self.assertEqual((len(engine.calls), result["text"]), (1, "Cá thử xanh thường bay"))
        self.assertEqual(result["grounding"]["source"]["title"], "Cá thử xanh")

    def test_the_app_reads_leading_titles(self):
        self.assertTrue(LEADING_TITLES)
        self.assertTrue(app_grounding(self.index).titles)
        self.assertFalse(Grounding(search=self.search).titles)


class EndModel(StopModel):
    """After the prompt the end token is likeliest, then a line break, then "b"; after "b" a full stop is
    certain, and after a full stop the end is."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.line = byte_level_tokens(tokenizer).index(b"\n")

    def forward(self, x):
        logits = torch.full((*x.shape, self.size), -100.0)
        for row in range(x.shape[0]):
            last = x[row, -1].item()
            if last == self.t["."]:
                logits[row, :, 1] = 30.0
            elif last == self.t["b"]:
                logits[row, :, self.t["."]] = 30.0
            else:
                logits[row, :, 1], logits[row, :, self.line], logits[row, :, self.t["b"]] = 2.0, 1.0, 0.0
        return logits


class WordFirstTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = fixture()
        self.config = GenerationConfig(max_new_tokens=6, greedy=True, context_length=64, stop_at_sentence_end=True)

    def test_a_full_stop_alone_does_not_end_the_text(self):
        result = generate(StopModel(self.tokenizer), self.tokenizer, "q", self.config, special_ids=SPECIAL)
        self.assertEqual((result["continuation"], result["text"]), ("b.", "qb."))

    def test_the_text_does_not_end_before_a_word(self):
        result = generate(EndModel(self.tokenizer), self.tokenizer, "q", self.config, special_ids=SPECIAL)
        self.assertEqual((result["continuation"], result["stop"]), ("b.", "eos"))
        # Without the stop at a sentence end the text may end at once, as before.
        result = generate(
            EndModel(self.tokenizer),
            self.tokenizer,
            "q",
            replace(self.config, stop_at_sentence_end=False),
            special_ids=SPECIAL,
        )
        self.assertEqual((result["continuation"], result["stop"]), ("", "eos"))


if __name__ == "__main__":
    unittest.main()

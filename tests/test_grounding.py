"""Grounded continuation: the subject, the article lookup, the passage and how generation reads it."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from collections import Counter

from evaluate.generation import GenerationConfig, PassageCopy, generate, repetition_logits
from evaluate.utf8 import byte_level_tokens
from inference.grounding import (
    SEPARATOR,
    Grounding,
    fit_passage,
    generation_budget,
    strip_parentheses,
    subject_candidates,
    worded_subject,
    written_as_name,
)
from inference.retrieval import ReferenceSearch, head_names
from scripts.build_reference_index import build
from tests.test_prompt_boundary import fixture

SPECIAL = {"<bos>": 0, "<eos>": 1, "<pad>": 2}


class SubjectTests(unittest.TestCase):
    def test_text_before_la(self):
        self.assertEqual(subject_candidates("Hà Nội là"), ["Hà Nội"])
        self.assertEqual(subject_candidates("Magnus Carlsen  là một kỳ thủ"), ["Magnus Carlsen"])
        self.assertEqual(subject_candidates("Phở là một món ăn"), ["Phở"])
        self.assertEqual(subject_candidates("Vật lý học là"), ["Vật lý học"])

    def test_without_la_the_leading_capitalized_words(self):
        self.assertEqual(subject_candidates("Stephen King sinh năm"), ["Stephen King"])
        self.assertEqual(subject_candidates("Magnus Carlsen"), ["Magnus Carlsen"])
        self.assertEqual(subject_candidates("Theo Sở Y tế Hà Nội,"), ["Theo Sở Y", "Theo Sở"])
        self.assertEqual(subject_candidates("Hà Nội, thủ đô"), ["Hà Nội"])

    def test_no_subject(self):
        for prompt in ("Ngày xửa ngày xưa, có hai anh em", "Trong tương lai", " là gì", "là", "", "Paris có"):
            with self.subTest(prompt=prompt):
                self.assertEqual(subject_candidates(prompt), [])

    def test_pronouns_and_everyday_subjects_are_not_names(self):
        for prompt in (
            "Tôi là sinh viên",
            "Anh là người tốt",
            "Chúng ta là",
            "Mẹ tôi là",
            "Cô ấy là",
            "Hôm nay là ngày",
            "Toi la sinh vien",
            "Anh la nguoi tot",
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(subject_candidates(prompt), [])

    def test_titles_ending_in_a_demonstrative_are_names(self):
        self.assertEqual(subject_candidates("Làng Vũ Đại ngày ấy là"), ["Làng Vũ Đại ngày ấy"])

    def test_la_typed_without_accents(self):
        self.assertEqual(subject_candidates("Ha Noi la"), ["Ha Noi"])
        self.assertEqual(subject_candidates("Ha Noi la thu do"), ["Ha Noi"])
        # With accents elsewhere, "la" is not "là".
        self.assertEqual(subject_candidates("Hà Nội la"), ["Hà Nội"])

    def test_words_between_the_subject_and_la(self):
        self.assertEqual(worded_subject("Hà Nội hiện là"), ("Hà Nội", "Hà Nội là"))
        self.assertEqual(worded_subject("Lionel Messi hiện đang là"), ("Lionel Messi", "Lionel Messi là"))
        self.assertEqual(worded_subject("Nguyễn Du  được coi là nhà thơ"), ("Nguyễn Du", "Nguyễn Du là nhà thơ"))
        self.assertEqual(worded_subject("Hà Nội, hiện nay là"), ("Hà Nội", "Hà Nội là"))
        self.assertEqual(worded_subject("Bóng đá được coi là"), ("Bóng đá", "Bóng đá là"))
        self.assertEqual(worded_subject("Nước Anh vẫn luôn là"), ("Nước Anh", "Nước Anh là"))
        self.assertEqual(subject_candidates("Hà Nội hiện là"), ["Hà Nội hiện"])  # the lookup that comes first

    def test_words_that_are_not_taken_off(self):
        for prompt in (
            "Hà Nội là",
            "Paris không phải là",
            "Hà Nội từng là",
            "Sông Hồng còn được gọi là",
            "Nguyên nhân chính là",
            "Ngày nay cũng là",
            "Hiện nay là",
            "Vẫn còn là",
            "Không còn là",
            "Thành phố này hiện là",
            "Hiện ông đang là",
            "Ngoài ra, ông cũng là",
            "Ngoài ra còn là",
            "Việt Nam không được coi là",
            "Ông cũng là",
            "Ha Noi hien la",
            "Hà Nội Hiện là",
            "Hà Nội hiện",
            "Nếu được coi là",
            "Nếu, được coi là",
            "Ai cũng là",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(worded_subject(prompt))


class HeadNameTests(unittest.TestCase):
    def test_names_the_opening_sentence_gives(self):
        self.assertEqual(
            head_names("Thành phố Hồ Chí Minh (viết tắt TP.HCM) hay Sài Gòn, là thành phố lớn."),
            ["TP.HCM", "Thành phố Hồ Chí Minh", "Sài Gòn"],
        )
        self.assertEqual(
            head_names(
                "Hợp chúng quốc Hoa Kỳ (), gọi tắt là Hoa Kỳ (tiếng Anh: United States), "
                "hoặc ngắn gọn là Mỹ, là một quốc gia."
            ),
            ["United States", "Hợp chúng quốc Hoa Kỳ", "Hoa Kỳ", "Mỹ"],
        )
        self.assertEqual(head_names("Carbon hay Cacbon là một nguyên tố."), ["Carbon", "Cacbon"])

    def test_places_and_translations_are_not_names(self):
        self.assertEqual(head_names("Mã Tô, sinh tại Cáp Nhĩ Tân, Trung Quốc, là một diễn viên."), ["Mã Tô"])
        self.assertEqual(head_names("Bóng đá (tiếng Anh-Anh football) là một môn thể thao."), ["Bóng đá"])
        self.assertEqual(
            head_names("Vương (tiếng Anh: King) hay Chúa là một tước vị.", translations=False), ["Vương", "Chúa"]
        )
        self.assertEqual(head_names("Không có hệ từ trong câu này."), [])

    def test_a_label_before_a_colon_is_not_a_name(self):
        self.assertEqual(
            head_names(
                "Twice (; tiếng Nhật: トゥワイス, Hepburn: To~uwaisu; thường được viết cách điệu "
                "là TWICE) là một nhóm nhạc nữ Hàn Quốc."
            ),
            ["Twice"],
        )

    def test_a_sentence_about_another_name_gives_none(self):
        text = "Nguyên là một quan nhỏ của Tào Ngụy, sau theo Thục Hán."
        self.assertEqual(head_names(text), ["Nguyên"])
        self.assertEqual(head_names(text, title="Khương Duy"), [])
        self.assertEqual(
            head_names(
                "Hợp chúng quốc Hoa Kỳ, gọi tắt là Hoa Kỳ, hoặc ngắn gọn là Mỹ, là một quốc gia.", title="Hoa Kỳ"
            ),
            ["Hợp chúng quốc Hoa Kỳ", "Hoa Kỳ", "Mỹ"],
        )
        self.assertEqual(
            head_names("Жук (tên khác: Zhuk) là một loài.", title="Жук"), ["Zhuk", "Жук"]
        )  # no word to compare


class PassageTests(unittest.TestCase):
    def test_parentheses_are_dropped(self):
        self.assertEqual(
            strip_parentheses("Hans Zimmer (; sinh ngày 12 tháng 9 năm 1957) là một nhạc sĩ."),
            "Hans Zimmer là một nhạc sĩ.",
        )
        self.assertEqual(strip_parentheses("A (b (c) d) là x (y), z."), "A là x, z.")

    def test_whole_sentences_within_the_budget(self):
        tokenizer = fixture()  # roughly one token per character
        text = "Một hai. Ba bốn năm. Sáu."
        count = lambda s: len(tokenizer.encode(s).ids)
        self.assertEqual(fit_passage(text, tokenizer, count(text)), text)
        self.assertEqual(fit_passage(text, tokenizer, count("Một hai. Ba bốn năm.")), "Một hai. Ba bốn năm.")
        self.assertEqual(fit_passage(text, tokenizer, count("Một hai.")), "Một hai.")
        self.assertEqual(fit_passage(text, tokenizer, count("Một")), "Một")  # long first sentence: whole words
        self.assertIsNone(fit_passage(text, tokenizer, 1))

    def test_budget_leaves_room_for_every_new_token(self):
        tokenizer = fixture()
        config = GenerationConfig(max_new_tokens=10, context_length=64)
        self.assertEqual(generation_budget(tokenizer, "abc", config), 64 - 1 - 3 - 10)


class FakeSearch:
    meta = {"database_sha256": "0" * 64, "corpus_date": "2023"}

    def __init__(self, articles):
        self.articles, self.asked = articles, []

    def article(self, name, *, accented=None):
        self.asked.append(name)
        return self.articles.get(name)


class GroundingTests(unittest.TestCase):
    def setUp(self):
        article = {
            "article_id": "7",
            "title": "Stephen King",
            "url": "u",
            "excerpt": "Stephen King (sinh 1947) là nhà văn. Ông viết nhiều truyện.",
        }
        self.search = FakeSearch({"Stephen King": article})
        self.tokenizer = fixture()

    def test_context_is_the_passage_and_a_paragraph_break(self):
        grounding = Grounding(search=self.search)
        context, source = grounding.context("Stephen King là", self.tokenizer, 200)
        self.assertEqual(context, "Stephen King (sinh 1947) là nhà văn. Ông viết nhiều truyện." + SEPARATOR)
        self.assertEqual(
            (source["title"], source["subject"], source["article_id"]), ("Stephen King", "Stephen King", "7")
        )
        self.assertIsNone(source["match"])  # a search that does not say how it found the article
        clean, _ = Grounding(search=self.search, clean=True).context("Stephen King sinh năm", self.tokenizer, 200)
        self.assertEqual(clean, "Stephen King là nhà văn. Ông viết nhiều truyện." + SEPARATOR)

    def test_short_budget_keeps_the_first_sentence(self):
        context, _ = Grounding(search=self.search).context("Stephen King là", self.tokenizer, 45)
        self.assertEqual(context, "Stephen King (sinh 1947) là nhà văn." + SEPARATOR)

    def test_unknown_subject_or_no_room_gives_no_context(self):
        grounding = Grounding(search=self.search)
        self.assertEqual(grounding.context("Hà Nội là", self.tokenizer, 200), (None, None))
        self.assertEqual(grounding.context("Ngày xửa ngày xưa", self.tokenizer, 200), (None, None))
        self.assertEqual(grounding.context("Stephen King là", self.tokenizer, 3), (None, None))


class RecordingEngine:
    def __init__(self, tokenizer):
        self.tokenizer, self.calls = tokenizer, []

    def complete(self, prompt, config, *, cancel_event=None, context=None):
        self.calls.append((prompt, context))
        return {"prompt": prompt, "continuation": " x", "text": prompt + " x"}


class GroundedCompleteTests(unittest.TestCase):
    def test_result_names_the_lookup_and_the_article(self):
        article = {"article_id": "7", "title": "Stephen King", "url": "u", "excerpt": "Stephen King là nhà văn."}
        engine = RecordingEngine(fixture())
        grounding = Grounding(search=FakeSearch({"Stephen King": article}))
        config = GenerationConfig(max_new_tokens=5, context_length=128)
        found = grounding.complete(engine, "Stephen King là", config)
        self.assertEqual(engine.calls[-1], ("Stephen King là", "Stephen King là nhà văn." + SEPARATOR))
        self.assertEqual(
            (found["grounding"]["subjects"], found["grounding"]["source"]["title"]), (["Stephen King"], "Stephen King")
        )
        missing = grounding.complete(engine, "Ông Ba là", config)
        self.assertEqual(
            (engine.calls[-1][1], missing["grounding"]["subjects"], missing["grounding"]["source"]),
            (None, ["Ông Ba"], None),
        )
        story = grounding.complete(engine, "Ngày xửa ngày xưa", config)
        self.assertEqual((story["grounding"]["subjects"], story["grounding"]["source"]), ([], None))


class ArticleLookupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        rows = [
            {
                "id": "1",
                "title": "Đà Nẵng",
                "url": "https://vi.wikipedia.org/wiki/Da_Nang",
                "text": "Đà Nẵng là một thành phố ở Việt Nam. Đoạn văn kiểm thử đủ dài để được lập chỉ mục và giữ nguyên.",
            },
            {
                "id": "2",
                "title": "Dã Năng",
                "url": "https://vi.wikipedia.org/wiki/Da_Nang_2",
                "text": "Dã Năng là một tên dùng trong dữ liệu kiểm thử, trùng chữ với Đà Nẵng khi bỏ dấu.",
            },
            {
                "id": "3",
                "title": "Carbon",
                "url": "https://vi.wikipedia.org/wiki/Carbon",
                "text": "Carbon hay Cacbon (tên gọi trong dữ liệu mẫu), là một nguyên tố hóa học. Đoạn này kiểm tra tên đồng nghĩa.",
            },
            {
                "id": "4",
                "title": "Ông bà",
                "url": "https://vi.wikipedia.org/wiki/Ong_ba",
                "text": "Ông bà là cách gọi cha mẹ của cha hoặc mẹ. Đoạn văn kiểm thử đủ dài để được lập chỉ mục.",
            },
        ]
        corpus = root / "data.jsonl"
        corpus.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        build([corpus], root / "index")
        self.search = ReferenceSearch(root / "index")

    def test_exact_title_alias_and_ambiguity(self):
        self.assertEqual(self.search.article("Đà Nẵng")["article_id"], "1")
        self.assertEqual(self.search.article("Dã Năng")["article_id"], "2")
        self.assertIsNone(self.search.article("Da Nang"))  # two titles, neither written this way
        self.assertEqual(self.search.article("Cacbon")["title"], "Carbon")
        self.assertIsNone(self.search.article("Thành phố"))
        self.assertEqual(self.search.article("ông bà")["article_id"], "4")
        self.assertIsNone(self.search.article("Ông Ba"))  # same letters, other accents
        self.assertIsNone(self.search.article("Cac bon"))
        self.assertIsNone(self.search.article("  "))


class NameLookupTests(unittest.TestCase):
    """Short names, other names, names without accents and acronyms, on a small index."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        tail = " Đoạn văn kiểm thử này đủ dài để được lập chỉ mục trong bộ tra cứu."
        rows = [
            ("1", "Lionel Messi", "Lionel Andrés Messi, còn được gọi là Leo Messi, là một cầu thủ bóng đá."),
            ("2", "Messi (phim 2014)", "Messi là một bộ phim tài liệu năm 2014 về một cầu thủ bóng đá."),
            ("3", "Rodrigo Messi", "Rodrigo Messi là anh trai và người đại diện của một cầu thủ bóng đá."),
            ("4", "FC Barcelona", "FC Barcelona là một câu lạc bộ bóng đá, nơi Lionel Messi chơi nhiều năm."),
            ("5", "Inter Miami", "Inter Miami là một câu lạc bộ bóng đá, nơi Lionel Messi chơi từ năm 2023."),
            ("6", "Argentina", "Argentina là một quốc gia ở Nam Mỹ, đội tuyển có Lionel Messi làm đội trưởng."),
            (
                "7",
                "Thành phố Hồ Chí Minh",
                "Thành phố Hồ Chí Minh (viết tắt TP.HCM) hay Sài Gòn, là thành phố lớn nhất Việt Nam.",
            ),
            ("8", "Vương tước", "Vương (tiếng Anh: King) hay Chúa là một tước vị của chế độ phong kiến."),
            ("9", "ALI (ban nhạc)", "ALI là một ban nhạc Nhật Bản thành lập tại Tokyo vào năm 2016."),
            ("10", "UNESCO", "UNESCO là một tổ chức của Liên Hợp Quốc về giáo dục, khoa học và văn hóa."),
            ("11", "Dụng", "Dụng là một họ của người Trung Quốc, bắt nguồn từ tên nước Dụng thời cổ."),
            ("12", "Khương Duy", "Nguyên là một quan nhỏ của Tào Ngụy, sau theo Thục Hán và làm đại tướng."),
        ]
        corpus = root / "data.jsonl"
        corpus.write_text(
            "".join(
                json.dumps(
                    {"id": i, "title": t, "url": "https://vi.wikipedia.org/wiki/T" + i, "text": text + tail},
                    ensure_ascii=False,
                )
                + "\n"
                for i, t, text in rows
            ),
            encoding="utf-8",
        )
        build([corpus], root / "index")
        self.search = ReferenceSearch(root / "index")
        self.search.LEAST = 1  # a handful of mentions in this index stands for a well-known article
        self.found = lambda name: (lambda a: a and (a["title"], a["match"]))(self.search.article(name))

    def test_exact_title(self):
        self.assertEqual(self.found("Lionel Messi"), ("Lionel Messi", "title"))
        self.assertEqual(self.found("argentina"), ("Argentina", "title"))
        self.assertIsNone(self.search._names)  # exact titles are found without the name table
        self.assertIsNone(self.search.exact_title("Messi"))
        self.assertEqual(self.search.exact_title("ali (ban nhạc)"), "9")  # only "ALI" is in capitals
        self.assertEqual(self.search.exact_title("UNESCO"), "10")
        self.assertIsNone(self.search.exact_title("Unesco"))

    def test_exact_title_agrees_with_the_name_table(self):
        index = self.search.names()
        for title in index.titles.values():
            for name in (title, title.lower(), title.upper()):
                typed, exact = name.casefold(), []
                for article_id, kind in index.written.get(typed, {}).items():
                    if kind == "title" and (name.isupper() or typed not in index.acronyms.get(article_id, ())):
                        exact.append(article_id)
                with self.subTest(name=name):
                    self.assertEqual(self.search.exact_title(name), exact[0] if len(exact) == 1 else None)

    def test_short_name_picks_the_best_known(self):
        self.assertEqual(self.search.mentions("1"), 3)
        self.assertEqual(self.search.mentions("2"), 0)  # the parenthesis is part of the title
        self.assertEqual(self.found("Messi"), ("Lionel Messi", "short name"))
        self.assertEqual(self.found("messi"), ("Messi (phim 2014)", "base"))  # not capitalized: no short name
        self.search.RATIO = 4  # 3 mentions against 1 is then no clear margin
        self.assertIsNone(self.found("Messi"))

    def test_name_shared_by_many_titles_needs_a_known_article(self):
        self.search.SHORT_CANDIDATES = 1  # "Messi" ends two titles: too many to try
        self.assertIsNone(self.found("Messi"))  # only the film is left, and it is not mentioned

    def test_other_names_and_names_without_accents(self):
        self.assertEqual(self.found("Leo Messi"), ("Lionel Messi", "alias"))
        self.assertEqual(self.found("Sài Gòn"), ("Thành phố Hồ Chí Minh", "alias"))
        self.assertEqual(self.found("Sai Gon"), ("Thành phố Hồ Chí Minh", "without accents"))
        self.assertEqual(self.found("Thanh pho Ho Chi Minh"), ("Thành phố Hồ Chí Minh", "without accents"))
        self.assertIsNone(self.found("Sài Gon"))  # accents typed, and not these
        self.assertIsNone(self.found("Nguyên"))  # the article "Khương Duy" begins with another name

    def test_translations_of_common_nouns_and_acronyms(self):
        self.assertIsNone(self.found("King"))
        self.assertEqual(self.found("Chúa"), ("Vương tước", "alias"))
        self.assertEqual(self.found("ALI"), ("ALI (ban nhạc)", "base"))
        self.assertIsNone(self.found("Ali"))
        self.assertEqual(self.found("TP.HCM"), ("Thành phố Hồ Chí Minh", "alias"))
        self.assertIsNone(self.found("Tp.hcm"))

    def test_grounding_uses_the_lookup(self):
        grounding = Grounding(search=self.search)
        grounding.prepare()
        self.assertIsNotNone(self.search._names)
        Grounding(search=FakeSearch({})).prepare()  # a search without a name table
        source = grounding.source("Messi là cầu thủ")
        self.assertEqual((source["subject"], source["title"], source["match"]), ("Messi", "Lionel Messi", "short name"))
        self.assertEqual(grounding.source("Sai Gon la")["title"], "Thành phố Hồ Chí Minh")
        self.assertIsNone(grounding.source("Anh là người tốt"))

    def test_accents_are_judged_on_the_whole_prompt(self):
        grounding = Grounding(search=self.search)
        self.assertEqual(self.found("Dung"), ("Dụng", "without accents"))  # the name alone has none
        self.assertIsNone(grounding.source("Dung là một cô gái"))  # typed with accents: "Dung" is meant as is
        self.assertEqual(grounding.source("Dung la mot ho")["title"], "Dụng")

    def test_words_before_la_are_taken_off_the_subject(self):
        grounding = Grounding(search=self.search, words=True)
        source = grounding.source("Lionel Messi hiện đang là")
        self.assertEqual(
            (source["subject"], source["title"], source["read_as"]), ("Lionel Messi", "Lionel Messi", "Lionel Messi là")
        )
        self.assertEqual(grounding.source("Sài Gòn vẫn là")["title"], "Thành phố Hồ Chí Minh")
        self.assertNotIn("read_as", grounding.source("Lionel Messi là"))
        self.assertIsNone(Grounding(search=self.search).source("Lionel Messi hiện đang là"))  # off unless asked for
        self.assertIsNone(grounding.source("Câu lạc bộ bóng đá hiện là"))  # no article of that name
        self.assertEqual(grounding.source("Vương tước cũng là")["match"], "title")  # a title needs no capital
        self.assertEqual(self.found("Khương duy"), ("Khương Duy", "title"))
        self.assertIsNone(grounding.source("Khương duy cũng là"))  # the title is a name, the subject is not typed so
        self.assertEqual(grounding.source("vương tước cũng là")["title"], "Vương tước")
        self.assertIsNone(grounding.source("Lionel Messi không được coi là"))
        on = lambda made: made.info["words_before_copula"]
        self.assertEqual(
            (on(grounding), on(Grounding(search=self.search)), on(Grounding(search=FakeSearch({}), words=True))),
            (True, False, False),
        )

    def test_a_lone_word_must_be_written_as_a_name(self):
        grounding = Grounding(search=self.search, words=True)
        self.assertTrue(written_as_name(self.search, "Messi"))  # "Lionel Messi", "Leo Messi" … inside sentences
        self.assertFalse(written_as_name(self.search, "Dụng"))  # once inside a sentence
        self.assertFalse(written_as_name(self.search, "Bóng"))  # written small: "bóng đá"
        self.assertEqual(grounding.source("Messi hiện là")["title"], "Lionel Messi")
        self.assertEqual(grounding.source("Dụng cũng là")["match"], "title")  # the title of its own article
        self.assertEqual(self.found("Vương"), ("Vương tước", "alias"))
        self.assertIsNone(grounding.source("Vương cũng là"))  # another name of an article, not written as a name

    def test_the_model_reads_the_prompt_without_the_words(self):
        tokenizer = fixture()
        grounding = Grounding(search=self.search, words=True)
        context, source = grounding.context("Lionel Messi hiện đang là", tokenizer, 400)
        self.assertEqual(source["read_as"], "Lionel Messi là")
        self.assertTrue(context.startswith("Lionel Andrés Messi, còn được gọi là Leo Messi"))
        engine = RecordingEngine(tokenizer)
        config = GenerationConfig(max_new_tokens=5, context_length=512)
        result = grounding.complete(engine, "Lionel Messi hiện đang là ", config)
        self.assertEqual(engine.calls[-1], ("Lionel Messi là ", context))
        shown = tokenizer.decode(tokenizer.encode("Lionel Messi hiện đang là ", add_special_tokens=False).ids)
        self.assertEqual((result["prompt"], result["text"]), ("Lionel Messi hiện đang là ", shown + " x"))
        self.assertEqual(result["grounding"]["subjects"], ["Lionel Messi hiện đang", "Lionel Messi"])
        grounding.complete(engine, "Lionel Messi là", config)
        self.assertEqual(engine.calls[-1][0], "Lionel Messi là")


class ScriptedModel(torch.nn.Module):
    """Prefers "b" after "a", then ends the text."""

    config = SimpleNamespace(context_length=64)

    def __init__(self, tokenizer):
        super().__init__()
        raw = byte_level_tokens(tokenizer)
        self.size, self.a, self.b, self.c = len(raw), raw.index(b"a"), raw.index(b"b"), raw.index(b"c")
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x[0].tolist())
        logits = torch.full((*x.shape, self.size), -100.0)
        last = x[0, -1]
        logits[..., self.b] = torch.where(last == self.a, 10.0, -100.0)
        logits[..., self.c] = 5.0
        logits[..., 1] = torch.where(last == self.a, -100.0, 20.0)
        return logits


class ContextGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = fixture()
        self.config = GenerationConfig(
            max_new_tokens=3, greedy=True, context_length=64, no_repeat_ngram_size=2, repetition_penalty=1.5
        )

    def run_with(self, prompt, context=None):
        model = ScriptedModel(self.tokenizer)
        result = generate(model, self.tokenizer, prompt, self.config, special_ids=SPECIAL, context=context)
        return model, result

    def test_context_comes_first_and_is_left_out_of_the_text(self):
        model, result = self.run_with("a", context="xab" + SEPARATOR)
        ids = lambda text: self.tokenizer.encode(text).ids
        self.assertEqual(model.inputs[0], [0, *ids("xab" + SEPARATOR), *ids("a")])
        self.assertEqual(result["text"], "ab")
        self.assertEqual(result["context"], "xab" + SEPARATOR)
        self.assertEqual(result["context_tokens"], len(ids("xab" + SEPARATOR)))

    def test_repetition_filters_ignore_the_context(self):
        _, grounded = self.run_with("a", context="xab" + SEPARATOR)
        _, inline = self.run_with("xab" + SEPARATOR + "a")
        self.assertEqual(grounded["continuation"], "b")
        self.assertEqual(inline["continuation"], "c")  # "a b" was already in the prompt

    def test_passage_ngrams_let_a_repeat_of_the_passage_through(self):
        _, held = self.run_with("aba", context="xab" + SEPARATOR)
        self.assertEqual(held["continuation"], "c")  # "a b" is in the prompt: banned
        self.config = replace(self.config, passage_ngrams=True)
        _, let = self.run_with("aba", context="xab" + SEPARATOR)
        self.assertEqual(let["continuation"], "b")  # the passage has "a b" too
        _, other = self.run_with("aba", context="xyz" + SEPARATOR)
        self.assertEqual(other["continuation"], "c")  # not an n-gram of this passage
        _, plain = self.run_with("aba")
        self.assertEqual(plain["continuation"], "c")  # no passage: the option does nothing

    def test_the_passage_is_copied_as_often_as_it_holds_the_words(self):
        config = replace(self.config, repetition_penalty=1.0)
        once, twice = Counter({(5, 6): 1}), Counter({(5, 6): 2})
        banned = lambda sequence, allowed, start: bool(
            torch.isinf(repetition_logits(torch.zeros(9), sequence, config, None, allowed, start)[6])
        )
        self.assertTrue(banned([5, 6, 5], None, 2))  # the plain ban
        self.assertFalse(banned([5, 6, 5], once, 2))  # "5 6" stands in the prompt alone: once more
        self.assertTrue(banned([5, 6, 5, 6, 5], once, 2))  # the new tokens have written it once already
        self.assertFalse(banned([5, 6, 5, 6, 5], twice, 2))
        self.assertTrue(banned([5, 6, 5], once, 0))  # no prompt: the first "5 6" was a new token
        self.assertTrue(banned([5, 6, 5], Counter({(7, 6): 3}), 2))  # another n-gram of the passage

    def test_a_number_is_the_one_that_follows_the_same_tokens_in_the_passage(self):
        raw = byte_level_tokens(self.tokenizer)
        ids = lambda text: self.tokenizer.encode(text).ids
        at = lambda text: ids(text)[0]
        copy = PassageCopy(ids("xa7 ya8"), replace(self.config, passage_number_context=2), raw, SPECIAL["<eos>"])
        after = copy.scores(torch.zeros(len(raw)), ids("qxa"), True)
        self.assertEqual(float(after[at("7")]), 0.0)  # "x a" stands before "7"
        self.assertTrue(torch.isinf(after[at("8")]))  # the number of another place
        self.assertTrue(torch.isinf(after[at("3")]))  # a number the passage does not have
        self.assertEqual(float(after[at("b")]), 0.0)  # words stay free
        free = copy.scores(torch.zeros(len(raw)), ids("qza"), True)
        self.assertEqual(float(free[at("3")]), 0.0)  # "z a" is not in the passage: no rule

    def test_passage_follow_prefers_what_comes_next_in_the_passage(self):
        _, plain = self.run_with("qxa", context="qxac" + SEPARATOR)
        self.assertEqual(plain["continuation"], "b")  # the model's own choice after "a"
        self.config = replace(self.config, passage_follow=10.0)
        _, held = self.run_with("qxa", context="qxac" + SEPARATOR)
        self.assertEqual(held["continuation"], "c")  # "q x a" stands in the passage before "c"
        _, other = self.run_with("qxa", context="xac" + SEPARATOR)
        self.assertEqual(other["continuation"], "b")  # only two of the last three tokens stand there
        _, alone = self.run_with("qxa")
        self.assertEqual(alone["continuation"], "b")  # no passage: the option does nothing

    def test_passage_follow_leaves_the_end_of_the_text_to_the_model(self):
        self.config = replace(self.config, passage_follow=30.0)
        _, result = self.run_with("qxa", context="qxacc" + SEPARATOR)
        # After "c" the model ends the text; the passage goes on with another "c", which the bonus
        # alone would have put first.
        self.assertEqual(result["continuation"], "c")
        self.assertEqual(result["stop"], "eos")

    def test_passage_follow_place_stays_with_the_place_being_copied(self):
        raw = byte_level_tokens(self.tokenizer)
        ids = lambda text: self.tokenizer.encode(text).ids
        at = lambda text: ids(text)[0]
        passage = ids("pqxab zqxac")  # "q x a" stands twice: before "b" and before "c"
        config = replace(self.config, passage_follow=4.0)
        both = PassageCopy(passage, config, raw, SPECIAL["<eos>"]).scores(torch.zeros(len(raw)), ids("pqxa"), True)
        self.assertEqual((float(both[at("b")]), float(both[at("c")])), (4.0, 4.0))
        copy = PassageCopy(passage, replace(config, passage_follow_place=True), raw, SPECIAL["<eos>"])
        first = copy.scores(torch.zeros(len(raw)), ids("pqxa"), True)
        self.assertEqual((float(first[at("b")]), float(first[at("c")])), (4.0, 0.0))  # "p" before: the first place
        second = copy.scores(torch.zeros(len(raw)), ids("zqxa"), True)
        self.assertEqual((float(second[at("b")]), float(second[at("c")])), (0.0, 4.0))  # "z" before: the second
        either = copy.scores(torch.zeros(len(raw)), ids("yqxa"), True)
        self.assertEqual((float(either[at("b")]), float(either[at("c")])), (4.0, 4.0))  # no longer match: both
        short = copy.scores(torch.zeros(len(raw)), ids("qxa"), True)
        self.assertEqual((float(short[at("b")]), float(short[at("c")])), (4.0, 4.0))  # nothing before to compare

    def test_without_context_nothing_changes(self):
        _, plain = self.run_with("a")
        self.assertEqual(plain["continuation"], "b")
        self.assertNotIn("context", plain)

    def test_bad_context(self):
        for context in ("", "   ", 3):
            with self.subTest(context=context), self.assertRaises(ValueError):
                self.run_with("a", context=context)
        config = GenerationConfig(max_new_tokens=2, greedy=True, context_length=64, subject_contrast=1.0)
        with self.assertRaises(ValueError):
            generate(
                ScriptedModel(self.tokenizer),
                self.tokenizer,
                "a là",
                config,
                special_ids=SPECIAL,
                context="x" + SEPARATOR,
            )


if __name__ == "__main__":
    unittest.main()

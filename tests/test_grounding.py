"""Grounded continuation: the subject, the article lookup, the passage and how generation reads it."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from evaluate.generation import GenerationConfig, generate
from evaluate.utf8 import byte_level_tokens
from inference.grounding import (SEPARATOR, Grounding, fit_passage, generation_budget, strip_parentheses,
                                 subject_candidates)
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
        for prompt in ("Tôi là sinh viên", "Anh là người tốt", "Chúng ta là", "Mẹ tôi là", "Cô ấy là",
                       "Hôm nay là ngày", "Toi la sinh vien", "Anh la nguoi tot"):
            with self.subTest(prompt=prompt):
                self.assertEqual(subject_candidates(prompt), [])

    def test_titles_ending_in_a_demonstrative_are_names(self):
        self.assertEqual(subject_candidates("Làng Vũ Đại ngày ấy là"), ["Làng Vũ Đại ngày ấy"])

    def test_la_typed_without_accents(self):
        self.assertEqual(subject_candidates("Ha Noi la"), ["Ha Noi"])
        self.assertEqual(subject_candidates("Ha Noi la thu do"), ["Ha Noi"])
        # With accents elsewhere, "la" is not "là".
        self.assertEqual(subject_candidates("Hà Nội la"), ["Hà Nội"])


class HeadNameTests(unittest.TestCase):
    def test_names_the_opening_sentence_gives(self):
        self.assertEqual(head_names("Thành phố Hồ Chí Minh (viết tắt TP.HCM) hay Sài Gòn, là thành phố lớn."),
                         ["TP.HCM", "Thành phố Hồ Chí Minh", "Sài Gòn"])
        self.assertEqual(head_names("Hợp chúng quốc Hoa Kỳ (), gọi tắt là Hoa Kỳ (tiếng Anh: United States), "
                                    "hoặc ngắn gọn là Mỹ, là một quốc gia."),
                         ["United States", "Hợp chúng quốc Hoa Kỳ", "Hoa Kỳ", "Mỹ"])
        self.assertEqual(head_names("Carbon hay Cacbon là một nguyên tố."), ["Carbon", "Cacbon"])

    def test_places_and_translations_are_not_names(self):
        self.assertEqual(head_names("Mã Tô, sinh tại Cáp Nhĩ Tân, Trung Quốc, là một diễn viên."), ["Mã Tô"])
        self.assertEqual(head_names("Bóng đá (tiếng Anh-Anh football) là một môn thể thao."), ["Bóng đá"])
        self.assertEqual(head_names("Vương (tiếng Anh: King) hay Chúa là một tước vị.", translations=False),
                         ["Vương", "Chúa"])
        self.assertEqual(head_names("Không có hệ từ trong câu này."), [])

    def test_a_label_before_a_colon_is_not_a_name(self):
        self.assertEqual(head_names("Twice (; tiếng Nhật: トゥワイス, Hepburn: To~uwaisu; thường được viết cách điệu "
                                    "là TWICE) là một nhóm nhạc nữ Hàn Quốc."), ["Twice"])

    def test_a_sentence_about_another_name_gives_none(self):
        text = "Nguyên là một quan nhỏ của Tào Ngụy, sau theo Thục Hán."
        self.assertEqual(head_names(text), ["Nguyên"])
        self.assertEqual(head_names(text, title="Khương Duy"), [])
        self.assertEqual(head_names("Hợp chúng quốc Hoa Kỳ, gọi tắt là Hoa Kỳ, hoặc ngắn gọn là Mỹ, là một quốc gia.",
                                    title="Hoa Kỳ"), ["Hợp chúng quốc Hoa Kỳ", "Hoa Kỳ", "Mỹ"])
        self.assertEqual(head_names("Жук (tên khác: Zhuk) là một loài.", title="Жук"), ["Zhuk", "Жук"])  # no word to compare


class PassageTests(unittest.TestCase):
    def test_parentheses_are_dropped(self):
        self.assertEqual(strip_parentheses("Hans Zimmer (; sinh ngày 12 tháng 9 năm 1957) là một nhạc sĩ."),
                         "Hans Zimmer là một nhạc sĩ.")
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
        article = {"article_id": "7", "title": "Stephen King", "url": "u",
                   "excerpt": "Stephen King (sinh 1947) là nhà văn. Ông viết nhiều truyện."}
        self.search = FakeSearch({"Stephen King": article})
        self.tokenizer = fixture()

    def test_context_is_the_passage_and_a_paragraph_break(self):
        grounding = Grounding(search=self.search)
        context, source = grounding.context("Stephen King là", self.tokenizer, 200)
        self.assertEqual(context, "Stephen King (sinh 1947) là nhà văn. Ông viết nhiều truyện." + SEPARATOR)
        self.assertEqual((source["title"], source["subject"], source["article_id"]), ("Stephen King", "Stephen King", "7"))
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
        return {"text": prompt + " x"}


class GroundedCompleteTests(unittest.TestCase):
    def test_result_names_the_lookup_and_the_article(self):
        article = {"article_id": "7", "title": "Stephen King", "url": "u", "excerpt": "Stephen King là nhà văn."}
        engine = RecordingEngine(fixture())
        grounding = Grounding(search=FakeSearch({"Stephen King": article}))
        config = GenerationConfig(max_new_tokens=5, context_length=128)
        found = grounding.complete(engine, "Stephen King là", config)
        self.assertEqual(engine.calls[-1], ("Stephen King là", "Stephen King là nhà văn." + SEPARATOR))
        self.assertEqual((found["grounding"]["subjects"], found["grounding"]["source"]["title"]),
                         (["Stephen King"], "Stephen King"))
        missing = grounding.complete(engine, "Ông Ba là", config)
        self.assertEqual((engine.calls[-1][1], missing["grounding"]["subjects"], missing["grounding"]["source"]),
                         (None, ["Ông Ba"], None))
        story = grounding.complete(engine, "Ngày xửa ngày xưa", config)
        self.assertEqual((story["grounding"]["subjects"], story["grounding"]["source"]), ([], None))


class ArticleLookupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        rows = [{"id": "1", "title": "Đà Nẵng", "url": "https://vi.wikipedia.org/wiki/Da_Nang", "text": "Đà Nẵng là một thành phố ở Việt Nam. Đoạn văn kiểm thử đủ dài để được lập chỉ mục và giữ nguyên."},
                {"id": "2", "title": "Dã Năng", "url": "https://vi.wikipedia.org/wiki/Da_Nang_2", "text": "Dã Năng là một tên dùng trong dữ liệu kiểm thử, trùng chữ với Đà Nẵng khi bỏ dấu."},
                {"id": "3", "title": "Carbon", "url": "https://vi.wikipedia.org/wiki/Carbon", "text": "Carbon hay Cacbon (tên gọi trong dữ liệu mẫu), là một nguyên tố hóa học. Đoạn này kiểm tra tên đồng nghĩa."},
                {"id": "4", "title": "Ông bà", "url": "https://vi.wikipedia.org/wiki/Ong_ba", "text": "Ông bà là cách gọi cha mẹ của cha hoặc mẹ. Đoạn văn kiểm thử đủ dài để được lập chỉ mục."}]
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
        rows = [("1", "Lionel Messi", "Lionel Andrés Messi, còn được gọi là Leo Messi, là một cầu thủ bóng đá."),
                ("2", "Messi (phim 2014)", "Messi là một bộ phim tài liệu năm 2014 về một cầu thủ bóng đá."),
                ("3", "Rodrigo Messi", "Rodrigo Messi là anh trai và người đại diện của một cầu thủ bóng đá."),
                ("4", "FC Barcelona", "FC Barcelona là một câu lạc bộ bóng đá, nơi Lionel Messi chơi nhiều năm."),
                ("5", "Inter Miami", "Inter Miami là một câu lạc bộ bóng đá, nơi Lionel Messi chơi từ năm 2023."),
                ("6", "Argentina", "Argentina là một quốc gia ở Nam Mỹ, đội tuyển có Lionel Messi làm đội trưởng."),
                ("7", "Thành phố Hồ Chí Minh",
                 "Thành phố Hồ Chí Minh (viết tắt TP.HCM) hay Sài Gòn, là thành phố lớn nhất Việt Nam."),
                ("8", "Vương tước", "Vương (tiếng Anh: King) hay Chúa là một tước vị của chế độ phong kiến."),
                ("9", "ALI (ban nhạc)", "ALI là một ban nhạc Nhật Bản thành lập tại Tokyo vào năm 2016."),
                ("10", "UNESCO", "UNESCO là một tổ chức của Liên Hợp Quốc về giáo dục, khoa học và văn hóa."),
                ("11", "Dụng", "Dụng là một họ của người Trung Quốc, bắt nguồn từ tên nước Dụng thời cổ."),
                ("12", "Khương Duy", "Nguyên là một quan nhỏ của Tào Ngụy, sau theo Thục Hán và làm đại tướng.")]
        corpus = root / "data.jsonl"
        corpus.write_text("".join(json.dumps({"id": i, "title": t, "url": "https://vi.wikipedia.org/wiki/T" + i, "text": text + tail},
                                             ensure_ascii=False) + "\n" for i, t, text in rows), encoding="utf-8")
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
        self.config = GenerationConfig(max_new_tokens=3, greedy=True, context_length=64, no_repeat_ngram_size=2,
                                       repetition_penalty=1.5)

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
            generate(ScriptedModel(self.tokenizer), self.tokenizer, "a là", config, special_ids=SPECIAL,
                     context="x" + SEPARATOR)


if __name__ == "__main__":
    unittest.main()

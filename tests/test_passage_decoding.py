"""Decoding with a source passage: the number constraint, the passage contrast and the detail check."""

from types import SimpleNamespace
import unittest

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import torch

from evaluate.generation import ClaimConstraint, GenerationConfig, NumberConstraint, generate, number_words
from evaluate.utf8 import byte_level_tokens
from evaluate.wiki_eval import compare_profiles, passage_details, summarize_continuations
from inference.grounding import SEPARATOR
from tests.test_prompt_boundary import fixture

SPECIAL = {"<bos>": 0, "<eos>": 1, "<pad>": 2}


class NumberConstraintTests(unittest.TestCase):
    def setUp(self):
        self.constraint = NumberConstraint(fixture(), "Sinh năm 1990, có 1.000 người. ")
        self.ids = {text: i for i, text in enumerate(self.constraint.texts)}

    def allowed(self, written, token):
        banned = self.constraint.banned(written)
        return None if banned is None else self.ids[token] not in banned

    def test_numbers_must_come_from_the_passage(self):
        cases = [
            ("năm ", "1", True),
            ("năm ", "2", False),
            ("năm 19", "9", True),
            ("năm 19", "8", False),
            ("năm 1990", "0", False),
            ("x", "a", True),
        ]
        for written, token, expected in cases:
            with self.subTest(written=written, token=token):
                self.assertEqual(self.allowed(written, token), expected)

    def test_an_unfinished_number_must_go_on(self):
        for token in (" ", ".", ","):
            with self.subTest(token=token):
                self.assertFalse(self.allowed("năm 19", token))
        self.assertTrue(self.allowed("có 1.", "0"))
        self.assertFalse(self.allowed("có 1.", " "))

    def test_a_finished_number_may_end_the_sentence(self):
        self.assertTrue(self.allowed("năm 1990", "."))
        self.assertTrue(self.allowed("năm 1990.", " "))
        self.assertFalse(self.allowed("năm 1990.", "5"))

    def test_digits_match_with_or_without_separators(self):
        self.assertTrue(self.allowed("có 100", "0"))
        self.assertTrue(self.allowed("có 1000", " "))
        self.assertTrue(self.allowed("có 1.000", " "))

    def test_a_number_already_in_the_prompt_is_left_alone(self):
        self.assertIsNone(self.allowed("năm 2020", " "))

    def test_numbers_after_the_same_word(self):
        constraint = NumberConstraint(fixture(), "Sinh năm 1990, có 1.000 người. ", same_word=True)
        one = self.ids["1"]
        self.assertNotIn(one, constraint.banned("sinh năm "))
        self.assertIn(one, constraint.banned("thế kỷ "))  # "1990" follows "năm" in the passage
        self.assertNotIn(one, constraint.banned("có "))
        self.assertNotIn(self.ids["9"], constraint.banned("năm 1"))
        self.assertEqual(
            number_words("Sinh năm 1990, có 1.000 người (27 tháng 1)"),
            [("năm", "1990"), ("có", "1.000"), ("người", "27"), ("tháng", "1")],
        )


def word_tokenizer(words):
    """A byte-level tokenizer that writes each of ``words`` after a space as one token."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(161, 173)) + list(range(174, 256))
    codes, extra = list(printable), 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    spell = dict(zip(printable, map(chr, codes)))
    vocab = {s: i for i, s in enumerate(["<bos>", "<eos>", "<pad>", *sorted(pre_tokenizers.ByteLevel.alphabet())])}
    merges = []
    for word in words:
        text = "".join(spell[b] for b in (" " + word).encode("utf-8"))
        for k in range(1, len(text)):
            if text[: k + 1] not in vocab:
                merges.append((text[:k], text[k]))
                vocab[text[: k + 1]] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


CLAIM_WORDS = ("nhất", "tiên", "trong", "những", "các", "lớn")


class ClaimConstraintTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = word_tokenizer(CLAIM_WORDS)
        self.word = {w: self.tokenizer.encode(" " + w).ids[0] for w in CLAIM_WORDS}

    def banned_words(self, passage, written):
        banned = ClaimConstraint(self.tokenizer, passage).banned(written)
        return {w for w, i in self.word.items() if i in banned}

    def test_claims_the_passage_lacks(self):
        passage = "Paris là thủ đô của Pháp."
        self.assertEqual(self.banned_words(passage, "thành phố lớn"), {"nhất"})
        self.assertEqual(self.banned_words(passage, "người đầu"), {"nhất", "tiên"})
        self.assertEqual(self.banned_words(passage, "là một"), {"nhất", "trong"})
        self.assertEqual(self.banned_words(passage, "là một trong"), {"nhất", "những", "các"})
        self.assertEqual(self.banned_words(passage, "thống"), set())  # "thống nhất" is no superlative
        self.assertEqual(self.banned_words(passage, "lớn,"), set())  # the next word starts a new phrase

    def test_claims_the_passage_makes(self):
        passage = "Là một trong các thành phố lớn nhất, nơi đầu tiên có điện."
        for written in ("thành phố lớn", "người đầu", "là một", "là một trong"):
            with self.subTest(written=written):
                self.assertEqual(self.banned_words(passage, written) & {"tiên", "trong", "những", "các"}, set())
        self.assertNotIn("nhất", self.banned_words(passage, "thành phố lớn"))

    def test_the_frame_without_the_one_of_phrase(self):
        passage = "Đây là một trong hai thành phố của tỉnh."
        self.assertNotIn("trong", self.banned_words(passage, "là một"))
        self.assertLessEqual({"những", "các"}, self.banned_words(passage, "là một trong"))


class ClaimModel(torch.nn.Module):
    """Prefers " nhất" after " lớn", then "x"; any other last token ends the text."""

    config = SimpleNamespace(context_length=64)

    def __init__(self, tokenizer):
        super().__init__()
        self.size = tokenizer.get_vocab_size()
        self.lon, self.nhat = (tokenizer.encode(" " + w).ids[0] for w in ("lớn", "nhất"))
        self.x = tokenizer.encode("x").ids[0]

    def forward(self, x):
        logits = torch.full((*x.shape, self.size), -100.0)
        if x[0, -1].item() == self.lon:
            logits[..., self.nhat], logits[..., self.x] = 10.0, 5.0
        else:
            logits[..., 1] = 30.0
        return logits


class ClaimDecodingTests(unittest.TestCase):
    def run_with(self, context, **fields):
        tokenizer = word_tokenizer(CLAIM_WORDS)
        config = GenerationConfig(max_new_tokens=3, greedy=True, context_length=64, **fields)
        return generate(ClaimModel(tokenizer), tokenizer, "thành phố lớn", config, special_ids=SPECIAL, context=context)

    def test_a_superlative_needs_the_passage(self):
        self.assertEqual(self.run_with("y" + SEPARATOR)["continuation"], " nhất")
        held = self.run_with("y" + SEPARATOR, passage_claims=True)
        self.assertEqual((held["continuation"], held["claim_bans"]), ("x", 1))
        kept = self.run_with("thành phố lớn nhất" + SEPARATOR, passage_claims=True)
        self.assertEqual((kept["continuation"], kept["claim_bans"]), (" nhất", 0))


class ScriptedModel(torch.nn.Module):
    """After "a" prefers "7" to "1"; after anything else prefers "b" to "c", but with "x" anywhere in its input
    likes "c" almost as much as "b". Any of these four tokens ends the text."""

    config = SimpleNamespace(context_length=64)

    def __init__(self, tokenizer):
        super().__init__()
        raw = byte_level_tokens(tokenizer)
        self.size = len(raw)
        self.t = {name: raw.index(name.encode()) for name in ("a", "b", "c", "x", "1", "7")}
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x[0].tolist())
        logits = torch.full((*x.shape, self.size), -100.0)
        last = x[0, -1].item()
        if last in (self.t["b"], self.t["c"], self.t["1"], self.t["7"]):
            logits[..., 1] = 30.0
        elif last == self.t["a"]:
            logits[..., self.t["7"]], logits[..., self.t["1"]] = 12.0, 11.0
        else:
            seen = self.t["x"] in x[0].tolist()
            logits[..., self.t["b"]], logits[..., self.t["c"]] = 10.0, 9.0 if seen else 0.0
        return logits


class PassageDecodingTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = fixture()

    def run_with(self, prompt, context=None, **fields):
        model = ScriptedModel(self.tokenizer)
        config = GenerationConfig(max_new_tokens=4, greedy=True, context_length=64, **fields)
        return model, generate(model, self.tokenizer, prompt, config, special_ids=SPECIAL, context=context)

    def test_numbers_follow_the_passage(self):
        _, plain = self.run_with("a", context="x1" + SEPARATOR)
        _, held = self.run_with("a", context="x1" + SEPARATOR, passage_numbers=True)
        self.assertEqual(plain["continuation"], "7")
        self.assertEqual(held["continuation"], "1")
        self.assertEqual(held["number_bans"], 1)
        self.assertNotIn("number_bans", plain)

    def test_contrast_favours_what_the_passage_makes_likely(self):
        _, plain = self.run_with("q", context="x" + SEPARATOR)
        model, contrast = self.run_with("q", context="x" + SEPARATOR, passage_contrast=1.0)
        self.assertEqual(plain["continuation"], "b")
        self.assertEqual(contrast["continuation"], "c")
        ids = lambda text: self.tokenizer.encode(text).ids
        # The run without the passage reads <bos>, the prompt and the new tokens only.
        self.assertIn([0, *ids("q")], model.inputs)

    def test_the_floor_keeps_implausible_tokens_out(self):
        _, kept = self.run_with("q", context="x" + SEPARATOR, passage_contrast=1.0, passage_contrast_floor=0.5)
        self.assertEqual(kept["continuation"], "b")  # p(c) is about 0.27 of p(b), below the floor

    def test_without_a_passage_nothing_changes(self):
        for fields in (
            {"passage_contrast": 1.0},
            {"passage_numbers": True},
            {"passage_number_words": True},
            {"passage_claims": True},
            {"passage_ngrams": True},
            {"passage_number_context": 3},
            {"passage_follow": 2.0},
            {"passage_follow": 2.0, "passage_follow_place": True},
        ):
            with self.subTest(fields=fields):
                model, result = self.run_with("a", **fields)
                _, plain = self.run_with("a")
                self.assertEqual(result["continuation"], plain["continuation"])
                self.assertEqual(len(model.inputs), len(result["new_token_ids"]) + (result["stop"] == "eos"))

    def test_settings_are_checked(self):
        for fields in (
            {"passage_contrast": -1.0},
            {"passage_contrast": float("nan")},
            {"passage_contrast": True},
            {"passage_contrast_floor": 0.0},
            {"passage_contrast_floor": 1.5},
            {"passage_numbers": 1},
            {"passage_number_words": 1},
            {"passage_claims": "yes"},
            {"passage_ngrams": 1},
            {"passage_number_context": -1},
            {"passage_number_context": 1.5},
            {"passage_number_context": True},
            {"passage_follow": -1.0},
            {"passage_follow": float("nan")},
            {"passage_follow": True},
            {"passage_follow_place": 1},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                GenerationConfig(**fields)


PASSAGE = (
    "Hà Nội là thủ đô của Việt Nam, thành phố lớn thứ hai với 8.053.663 người năm 2019. "
    "Đây là một trong những đô thị cổ nhất."
)


class PassageDetailTests(unittest.TestCase):
    def test_details_found_in_the_passage(self):
        for text in (" thủ đô của Việt Nam, có 8053663 dân.", " một trong những thành phố cổ nhất."):
            with self.subTest(text=text):
                self.assertFalse(passage_details(text, PASSAGE, "Hà Nội là")["unsupported_detail"])

    def test_details_missing_from_the_passage(self):
        result = passage_details(" thành phố lớn nhất với 9 triệu dân năm 2019.", PASSAGE)
        self.assertTrue(result["unsupported_detail"])
        self.assertEqual(result["details"]["unsupported_numbers"], ["9"])
        self.assertEqual(result["details"]["unsupported_superlatives"], ["lớn nhất"])
        other = passage_details(" một trong những thủ đô đầu tiên.", "Paris là thủ đô của Pháp.")
        self.assertTrue(other["details"]["unsupported_one_of"])
        self.assertEqual(other["details"]["unsupported_superlatives"], ["đầu tiên"])

    def test_nhat_in_other_words_is_not_a_superlative(self):
        result = passage_details(" thống nhất đất nước, nhất là miền Nam, và nhất định thắng.", "Không có gì.")
        self.assertEqual(result["details"]["superlatives"], [])
        self.assertFalse(result["unsupported_detail"])

    def test_numbers_may_come_from_the_prompt(self):
        self.assertFalse(passage_details(" năm 1945.", PASSAGE, "Sau năm 1945,")["unsupported_detail"])

    def test_a_passage_number_in_another_place(self):
        result = passage_details(" sinh vào thế kỷ 2019.", PASSAGE)
        self.assertFalse(result["unsupported_detail"])
        self.assertEqual(result["details"]["misplaced_numbers"], ["2019"])
        self.assertEqual(passage_details(" năm 2019.", PASSAGE)["details"]["misplaced_numbers"], [])

    def test_without_a_passage_nothing_is_checked(self):
        self.assertEqual(passage_details(" năm 1945", None), {"details": None, "unsupported_detail": False})

    def test_summary_and_profile_comparison(self):
        def row(prompt_id, profile, text):
            checks = passage_details(text, PASSAGE)
            return {
                "id": prompt_id,
                "profile": profile,
                "off_template": [],
                "repeated_4gram_ratio": 0.0,
                "replacement_characters": 0,
                "kind_hit": None,
                "junk_symbols": 0,
                **checks,
            }

        outputs = []
        for i in range(12):
            outputs.append(row(f"p{i}", "base", " lớn nhất năm 1990."))
            outputs.append(row(f"p{i}", "new", " thủ đô của Việt Nam."))
        summary = summarize_continuations([o for o in outputs if o["profile"] == "base"])
        self.assertEqual(summary["outputs_with_unsupported_detail"], 12)
        self.assertEqual(summary["unsupported_numbers"], 12)
        report = {
            "task": "generate",
            "bundle": "b",
            "split": "dev",
            "data_sha256": "0",
            "limit": None,
            "profiles": {"base": {}, "new": {}},
            "outputs": outputs,
        }
        compared = compare_profiles(report, ["new"], ["base"], resamples=200)
        self.assertEqual(compared["unsupported_detail_rate_by_profile"], {"new": 0.0, "base": 1.0})
        self.assertEqual(compared["unsupported_detail_verdict"], "first lower")


if __name__ == "__main__":
    unittest.main()

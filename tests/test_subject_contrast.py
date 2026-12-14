"""Subject-contrastive decoding: the null prompt, the score and the steps it covers."""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import torch

from evaluate.generation import GenerationConfig, contrast_prompt, generate, subject_contrast_scores
from evaluate.next_token import next_token_probabilities
from evaluate.utf8 import byte_level_tokens
from tests.test_prompt_boundary import fixture

SPECIAL = {"<bos>": 0, "<eos>": 1, "<pad>": 2}


class ScriptedModel(torch.nn.Module):
    """Token "x" is likely after any subject; "y" only after the real one."""

    config = SimpleNamespace(context_length=32)

    def __init__(self, tokenizer, null_prompt):
        super().__init__()
        raw = byte_level_tokens(tokenizer)
        self.size, self.generic, self.specific = len(raw), raw.index(b"x"), raw.index(b"y")
        self.null_ids = tokenizer.encode(null_prompt, add_special_tokens=False).ids
        self.null_calls = 0

    def forward(self, x):
        is_null = x[0, 1 : 1 + len(self.null_ids)].tolist() == self.null_ids
        self.null_calls += is_null
        logits = torch.full((*x.shape, self.size), -100.0)
        logits[..., self.generic] = 5.0
        logits[..., self.specific] = 0.0 if is_null else 4.5
        return logits


class NullPromptTests(unittest.TestCase):
    def test_subject_is_the_text_before_the_word_la(self):
        self.assertEqual(contrast_prompt("Hà Nội là"), "Nó là")
        self.assertEqual(contrast_prompt("Hà Nội là thủ đô của"), "Nó là thủ đô của")
        self.assertEqual(contrast_prompt("Hà Nội là "), "Nó là ")
        self.assertEqual(contrast_prompt("Phở là một món ăn, bánh mì là"), "Nó là một món ăn, bánh mì là")

    def test_prompts_without_a_subject_are_left_alone(self):
        for prompt in ("Hà Nội làm", "Ông ấy lành bệnh", " là gì", "là", "Ngày xửa ngày xưa,", "", "   là"):
            with self.subTest(prompt=prompt):
                self.assertIsNone(contrast_prompt(prompt))


class ScoreTests(unittest.TestCase):
    def test_score_is_the_weighted_log_ratio_on_plausible_tokens(self):
        expert = torch.tensor([0.6, 0.3, 0.1]).log()
        null = torch.tensor([0.8, 0.1, 0.1]).log()
        scores = subject_contrast_scores(expert + 7, null - 3, 1.0, 0.2)
        expected = 2 * expert - null
        torch.testing.assert_close(scores[:2], expected[:2])
        self.assertEqual(float(scores[2]), -1e4)  # 0.1 < 0.2 * 0.6
        self.assertEqual(int(scores.argmax()), 1)
        torch.testing.assert_close(subject_contrast_scores(expert, null, 0.0, 1.0)[0], expert[0])

    def test_config_validation(self):
        GenerationConfig(subject_contrast=1, subject_contrast_tokens=1, subject_contrast_floor=1.0)
        for fields in (
            {"subject_contrast": -0.1},
            {"subject_contrast": math.nan},
            {"subject_contrast": True},
            {"subject_contrast_tokens": 0},
            {"subject_contrast_tokens": 1.5},
            {"subject_contrast_floor": 0.0},
            {"subject_contrast_floor": 1.5},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                GenerationConfig(**fields)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = fixture()
        self.config = GenerationConfig(max_new_tokens=5, greedy=True, context_length=32)

    def run_generate(self, prompt, config):
        model = ScriptedModel(self.tokenizer, "Nó là")
        result = generate(model, self.tokenizer, prompt, config, special_ids=SPECIAL)
        return result, model.null_calls

    def test_off_by_default(self):
        result, null_calls = self.run_generate("Ab là", self.config)
        self.assertEqual(result["continuation"], "xxxxx")
        self.assertEqual(null_calls, 0)
        self.assertNotIn("subject_contrast_prompt", result)

    def test_contrast_covers_the_first_tokens_only(self):
        config = replace(self.config, subject_contrast=1.0, subject_contrast_tokens=2)
        result, null_calls = self.run_generate("Ab là", config)
        self.assertEqual(result["continuation"], "yyxxx")
        self.assertEqual(null_calls, 2)
        self.assertEqual(result["subject_contrast_prompt"], "Nó là")

    def test_floor_keeps_implausible_tokens_out(self):
        # p(y) / p(x) = exp(-0.5) is about 0.61.
        config = replace(self.config, subject_contrast=1.0, subject_contrast_floor=0.7)
        self.assertEqual(self.run_generate("Ab là", config)[0]["continuation"], "xxxxx")

    def test_prompt_without_subject_is_unchanged(self):
        config = replace(self.config, subject_contrast=1.0)
        result, null_calls = self.run_generate("Ab lành", config)
        self.assertEqual(result["continuation"], "xxxxx")
        self.assertEqual(null_calls, 0)
        self.assertIsNone(result["subject_contrast_prompt"])

    def test_next_token_view_uses_the_same_score(self):
        config = replace(self.config, subject_contrast=1.0)
        model = ScriptedModel(self.tokenizer, "Nó là")
        result = next_token_probabilities(model, self.tokenizer, "Ab là", config, special_ids=SPECIAL)
        self.assertEqual(result["greedy_token"], model.specific)
        self.assertGreater(float(result["raw"][model.generic]), float(result["raw"][model.specific]))


if __name__ == "__main__":
    unittest.main()

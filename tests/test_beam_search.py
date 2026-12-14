"""Beam search for a prompt written without a passage (``evaluate.generation.generate_beam``)."""

from types import SimpleNamespace
import unittest

import torch

from evaluate.generation import GenerationConfig, generate, generate_beam
from evaluate.utf8 import byte_level_tokens
from tests.test_prompt_boundary import fixture

SPECIAL = {"<bos>": 0, "<eos>": 1, "<pad>": 2}


class ForkModel(torch.nn.Module):
    """After the prompt "a" is a little likelier than "b". After "a" ten tokens are about equally likely ("c"
    just ahead, then a full stop); after "b" or "c" a full stop is certain, and after a full stop the end is.
    The likeliest whole text is "b.", which the one best token at each step ("a", "c", ".") never reaches."""

    config = SimpleNamespace(context_length=64)

    def __init__(self, tokenizer):
        super().__init__()
        raw = byte_level_tokens(tokenizer)
        self.size = len(raw)
        self.t = {name: raw.index(name.encode()) for name in "abcdefghijkl."}
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        logits = torch.full((*x.shape, self.size), -100.0)
        for row in range(x.shape[0]):
            last = x[row, -1].item()
            if last == self.t["."]:
                logits[row, :, 1] = 30.0
            elif last in (self.t["b"], self.t["c"]):
                logits[row, :, self.t["."]] = 30.0
            elif last == self.t["a"]:
                for name in "defghijkl.":
                    logits[row, :, self.t[name]] = 0.9
                logits[row, :, self.t["c"]] = 1.0
            else:
                logits[row, :, self.t["a"]], logits[row, :, self.t["b"]] = 0.4, 0.0
        return logits


class StopModel(ForkModel):
    """After the prompt a full stop is likelier than "b"; after "b" a full stop is certain."""

    def forward(self, x):
        logits = torch.full((*x.shape, self.size), -100.0)
        for row in range(x.shape[0]):
            last = x[row, -1].item()
            if last == self.t["."]:
                logits[row, :, 1] = 30.0
            elif last == self.t["b"]:
                logits[row, :, self.t["."]] = 30.0
            else:
                logits[row, :, self.t["."]], logits[row, :, self.t["b"]] = 1.0, 0.0
        return logits


class BeamSearchTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = fixture()
        self.config = GenerationConfig(max_new_tokens=6, greedy=True, context_length=64, stop_at_sentence_end=True)

    def test_the_likeliest_whole_text_wins(self):
        greedy = generate(ForkModel(self.tokenizer), self.tokenizer, "q", self.config, special_ids=SPECIAL)
        self.assertEqual(greedy["continuation"], "ac.")
        config = GenerationConfig(**{**self.config.__dict__, "beam_width": 2})
        model = ForkModel(self.tokenizer)
        beam = generate_beam(model, self.tokenizer, "q", config, special_ids=SPECIAL)
        self.assertEqual((beam["continuation"], beam["text"], beam["stop"]), ("b.", "qb.", "sentence_end"))
        self.assertEqual(beam["config"]["beam_width"], 2)
        self.assertEqual(self.tokenizer.decode(beam["new_token_ids"]), "b.")
        self.assertLessEqual(model.calls, 6)  # one batch of texts per step

    def test_a_text_without_a_sentence_end_is_returned_open(self):
        config = GenerationConfig(**{**self.config.__dict__, "beam_width": 2, "max_new_tokens": 1})
        beam = generate_beam(ForkModel(self.tokenizer), self.tokenizer, "q", config, special_ids=SPECIAL)
        self.assertEqual((beam["continuation"], beam["stop"]), ("a", "max_new_tokens"))

    def test_a_text_without_a_word_is_passed_over(self):
        # The likeliest finished text is the full stop alone; the text returned has a word.
        config = GenerationConfig(**{**self.config.__dict__, "beam_width": 2})
        beam = generate_beam(StopModel(self.tokenizer), self.tokenizer, "q", config, special_ids=SPECIAL)
        self.assertEqual((beam["continuation"], beam["stop"]), ("b.", "sentence_end"))

    def test_settings_are_checked(self):
        with self.assertRaises(ValueError):
            GenerationConfig(beam_width=-1)
        with self.assertRaises(ValueError):
            GenerationConfig(beam_width=2.0)
        with self.assertRaises(ValueError):
            generate_beam(ForkModel(self.tokenizer), self.tokenizer, "q", self.config, special_ids=SPECIAL)


if __name__ == "__main__":
    unittest.main()

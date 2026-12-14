"""Regression for byte-BPE separators at the end of a completion prefix."""

from types import SimpleNamespace
import unittest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from evaluate.generation import GenerationConfig, generate
from evaluate.utf8 import byte_level_tokens


def fixture():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {s: i for i, s in enumerate(['<bos>', '<eos>', '<pad>', *alphabet])}
    # Ġ is the reversible byte-level spelling of an ASCII space.
    pairs = [('Ġ', 'n'), ('Ġn', 'a'), ('Ġna', 'n'), ('Ġnan', 'g')]
    for a, b in pairs:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=pairs))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


class BoundaryModel(torch.nn.Module):
    config = SimpleNamespace(context_length=32)

    def __init__(self, tok):
        super().__init__()
        self.raw = byte_level_tokens(tok)
        self.space = self.raw.index(b' ')
        self.word = self.raw.index(b' nang')
        self.bad = self.raw.index(b'!')
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.detach().cpu().clone())
        logits = torch.full((*x.shape, len(self.raw)), -100.0, device=x.device)
        logits[..., self.word] = 10.0
        logits[..., self.bad] = torch.where(x == self.space, 20.0, -100.0)
        logits[..., 1] = torch.where((x == self.word) | (x == self.bad), 30.0, -100.0)
        return logits


class PromptBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tok = fixture()
        self.model = BoundaryModel(self.tok).train()
        self.special = {'<bos>': 0, '<eos>': 1, '<pad>': 2}

    def run_case(self, prompt, healed=False, **kw):
        return generate(
            self.model,
            self.tok,
            prompt,
            GenerationConfig(
                max_new_tokens=4, context_length=32, greedy=True, valid_utf8=True, heal_trailing_space=healed, **kw
            ),
            special_ids=self.special,
        )

    def test_reproduces_detached_space_and_preserves_original_prefix(self):
        bare = self.run_case('troi')
        old = self.run_case('troi ')
        self.assertEqual(bare['text'], 'troi nang')
        self.assertEqual(old['text'], 'troi !')
        for spaces in (' ', '   '):
            got = self.run_case('troi' + spaces, True)
            self.assertEqual(got['text'], 'troi' + spaces + 'nang')
            self.assertEqual(got['new_token_ids'], bare['new_token_ids'])
            self.assertEqual(got['normalized_prompt'], 'troi' + spaces)
            self.assertEqual(got['continuation'], 'nang')
            self.assertEqual(got['prompt_boundary']['decoded_model_text'], bare['text'])
            self.assertTrue(self.model.training)

    def test_first_token_is_conditioned_on_separator(self):
        # This model otherwise prefers a token that would join the preceding word.
        class NoSpace(BoundaryModel):
            def forward(self, x):
                y = super().forward(x)
                y[..., self.bad] = 50.0
                return y

        model = NoSpace(self.tok)
        r = generate(
            model,
            self.tok,
            'troi ',
            GenerationConfig(
                max_new_tokens=1, context_length=32, greedy=True, valid_utf8=True, heal_trailing_space=True
            ),
            special_ids=self.special,
        )
        self.assertEqual(r['text'], 'troi nang')

    def test_does_not_rewrite_empty_lines_or_indentation(self):
        for prompt in ('', ' ', '   ', 'troi\n ', 'troi\t ', 'troi\n', 'troi'):
            old = self.run_case(prompt)
            new = self.run_case(prompt, True)
            self.assertEqual(old['text'], new['text'])
            self.assertEqual(old['new_token_ids'], new['new_token_ids'])
            self.assertNotIn('prompt_boundary', new)

    def test_eos_and_cancel_keep_spaces(self):
        class EOS(BoundaryModel):
            def forward(self, x):
                y = super().forward(x)
                y[..., 1] = 100.0
                return y

        for model, cancel in [(EOS(self.tok), None), (self.model, SimpleNamespace(is_set=lambda: True))]:
            r = generate(
                model,
                self.tok,
                'troi  ',
                GenerationConfig(
                    max_new_tokens=4, context_length=32, greedy=True, valid_utf8=True, heal_trailing_space=True
                ),
                special_ids=self.special,
                cancel_event=cancel,
            )
            self.assertEqual(r['text'], 'troi  ')
            self.assertEqual(r['new_token_ids'], [])

    def test_configuration_requires_boolean(self):
        with self.assertRaisesRegex(ValueError, 'heal_trailing_space'):
            GenerationConfig(heal_trailing_space=1)


if __name__ == '__main__':
    unittest.main()

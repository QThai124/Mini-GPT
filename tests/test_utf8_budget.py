import unittest
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from evaluate.generation import GenerationConfig, generate
from evaluate.utf8 import UTF8Constraint


def byte_tokenizer(merged=False):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {t: i for i, t in enumerate(['<bos>', '<eos>', '<pad>', *alphabet])}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    if merged:
        # One token can complete all three remaining bytes of a four-byte codepoint.
        raw = UTF8Constraint(tokenizer).tokens
        by_byte = {b: tokenizer.id_to_token(i) for i, b in enumerate(raw) if len(b) == 1}
        a, b, c = [by_byte[bytes([v])] for v in (0x9F, 0x98, 0x80)]
        vocab[a + b] = len(vocab)
        vocab[a + b + c] = len(vocab)
        tokenizer.model = models.BPE(vocab=vocab, merges=[(a, b), (a + b, c)])
    return tokenizer


class EmojiModel(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        raw = UTF8Constraint(tokenizer).tokens
        self.ids = {b: i for i, b in enumerate(raw)}
        self.config = SimpleNamespace(context_length=8)
        self.size = len(raw)

    def forward(self, x):
        logits = torch.full((*x.shape, self.size), -100.0, device=x.device)
        logits[..., self.ids[b'a']] = 1.0
        logits[..., self.ids[b'\xf0']] = 5.0
        for before, after in ((b'\xf0', b'\x9f'), (b'\x9f', b'\x98'), (b'\x98', b'\x80')):
            logits[..., self.ids[after]] = torch.where(x == self.ids[before], 10.0, -100.0)
        return logits


class UTF8BudgetTests(unittest.TestCase):
    def test_budget_prevents_multibyte_dead_end_and_honors_merged_tokens(self):
        plain = UTF8Constraint(byte_tokenizer())
        ids = {b: i for i, b in enumerate(plain.tokens)}
        self.assertTrue(plain.allowed()[ids[b'\xf0']])
        self.assertFalse(plain.allowed(remaining_tokens=3)[ids[b'\xf0']])
        self.assertTrue(plain.allowed(remaining_tokens=4)[ids[b'\xf0']])
        plain.accept(ids[b'\xf0'])
        self.assertFalse(any(plain.allowed(final=True)))  # Original failure, now avoided before accepting F0.
        merged = UTF8Constraint(byte_tokenizer(merged=True))
        ids = {b: i for i, b in enumerate(merged.tokens)}
        self.assertTrue(merged.allowed(remaining_tokens=2)[ids[b'\xf0']])
        self.assertFalse(merged.allowed(remaining_tokens=1)[ids[b'\xf0']])

    def check_generation(self, device):
        tokenizer = byte_tokenizer()
        model = EmojiModel(tokenizer).train().to(device)
        special = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
        for budget, expected in ((1, 'a'), (2, 'aa'), (3, 'aaa'), (4, '😀')):
            config = GenerationConfig(max_new_tokens=budget, context_length=8, greedy=True, valid_utf8=True)
            single = generate(model, tokenizer, 'a', config, special_ids=special, device=device)
            self.assertEqual(single['continuation'], expected)
            self.assertTrue(model.training)

    def test_generation_honors_budget_cpu(self):
        self.check_generation('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_generation_honors_budget_cuda(self):
        self.check_generation('cuda')

    def test_invalid_budget_rejected(self):
        constraint = UTF8Constraint(byte_tokenizer())
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                constraint.allowed(remaining_tokens=bad)


if __name__ == '__main__':
    unittest.main()

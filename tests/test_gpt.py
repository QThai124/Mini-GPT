"""Functional checks of the self-implemented causal decoder."""

import unittest

import torch
from torch.nn import functional as F

from models.gpt import GPTConfig, GPTLanguageModel


class GPTTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.config = GPTConfig(vocab_size=32, context_length=8, n_layer=2,
                                n_head=2, n_embd=16, dropout=0)

    def test_shape_and_causal_independence(self) -> None:
        model = GPTLanguageModel(self.config).eval()
        tokens = torch.tensor([[0, 4, 5, 6, 7, 1, 2, 2]], dtype=torch.long)
        changed = tokens.clone()
        changed[:, 4:] = torch.tensor([[9, 8, 2, 2]])
        with torch.no_grad():
            original_logits = model(tokens)
            changed_logits = model(changed)
            prefix_logits = model(tokens[:, :4])
        self.assertEqual(tuple(original_logits.shape), (1, 8, 32))
        torch.testing.assert_close(original_logits[:, :4], changed_logits[:, :4])
        torch.testing.assert_close(original_logits[:, :4], prefix_logits)

    def test_right_padding_does_not_change_valid_logits(self) -> None:
        model = GPTLanguageModel(self.config).eval()
        prefix = torch.tensor([[0, 4, 5, 1]], dtype=torch.long)
        padded = torch.tensor([[0, 4, 5, 1, 2, 2, 2, 2]], dtype=torch.long)
        with torch.no_grad():
            torch.testing.assert_close(model(prefix), model(padded)[:, :4])

    def test_backward_and_small_batch_learning(self) -> None:
        model = GPTLanguageModel(self.config)
        inputs = torch.tensor([[0, 3, 4, 2], [0, 5, 6, 2]], dtype=torch.long)
        targets = torch.tensor([[3, 4, 1, -100], [5, 6, 1, -100]], dtype=torch.long)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []
        for _ in range(8):
            optimizer.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1),
                                   ignore_index=-100)
            self.assertTrue(torch.isfinite(loss).item())
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        self.assertLess(losses[-1], losses[0])

    def test_context_limit(self) -> None:
        model = GPTLanguageModel(self.config)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 9, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()

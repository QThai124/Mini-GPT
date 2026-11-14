"""Contract and learning checks for the LSTM baseline."""

import unittest

import torch
from torch.nn import functional as F

from models.lstm import LSTMConfig, LSTMLanguageModel


class LSTMTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_batch_contract_and_independent_windows(self) -> None:
        model = LSTMLanguageModel(
            LSTMConfig(vocab_size=32, embedding_dim=12, hidden_size=16,
                       num_layers=2, dropout=0.0)
        ).eval()
        input_ids = torch.tensor([[0, 4, 5, 1, 2], [0, 9, 1, 2, 2]], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids)
            repeated = model(input_ids)
            single = model(input_ids[:1])
        self.assertEqual(tuple(logits.shape), (2, 5, 32))
        torch.testing.assert_close(logits, repeated)
        torch.testing.assert_close(logits[:1], single)

    def test_loss_ignores_padded_targets_and_can_decrease(self) -> None:
        model = LSTMLanguageModel(
            LSTMConfig(vocab_size=12, embedding_dim=8, hidden_size=16,
                       num_layers=1, dropout=0.0)
        )
        inputs = torch.tensor([[0, 3, 4, 2], [0, 5, 6, 2]], dtype=torch.long)
        targets = torch.tensor([[3, 4, 1, -100], [5, 6, 1, -100]], dtype=torch.long)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

        losses = []
        for _ in range(12):
            optimizer.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1),
                                   ignore_index=-100)
            self.assertTrue(torch.isfinite(loss).item())
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        self.assertLess(losses[-1], losses[0])


if __name__ == "__main__":
    unittest.main()

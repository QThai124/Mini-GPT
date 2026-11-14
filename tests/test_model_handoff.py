"""Check the config and state_dict contract used by C's trainer."""

import tempfile
import unittest
from pathlib import Path

import torch

from models import GPTLanguageModel, LSTMLanguageModel, build_model


class ModelHandoffTests(unittest.TestCase):
    def test_repository_configs_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(42)
        for path, expected_type, expected_count in (
            ("configs/lstm_v1.json", LSTMLanguageModel, 9_977_856),
            ("configs/gpt_v1.json", GPTLanguageModel, 13_439_232),
        ):
            with self.subTest(path=path):
                model = build_model(path).eval()
                self.assertIsInstance(model, expected_type)
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected_count)
                sample = torch.tensor([[0, 4, 5, 1, 2]], dtype=torch.long)
                with torch.no_grad():
                    original = model(sample)
                with tempfile.TemporaryDirectory() as folder:
                    checkpoint = Path(folder) / "model.pt"
                    torch.save(model.state_dict(), checkpoint)
                    loaded = build_model(path).eval()
                    loaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                    with torch.no_grad():
                        torch.testing.assert_close(original, loaded(sample))


if __name__ == "__main__":
    unittest.main()

"""Check model construction, configuration and checkpoint compatibility."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from models import GPTConfig, GPTLanguageModel, LSTMConfig, LSTMLanguageModel, build_model, create_model


class ModelHandoffTests(unittest.TestCase):
    def test_mapping_and_file_preserve_initialization_and_config(self):
        cases = (
            (
                {
                    "model_type": "gpt",
                    "vocab_size": 32,
                    "context_length": 8,
                    "n_layer": 1,
                    "n_head": 2,
                    "n_embd": 16,
                    "dropout": 0.0,
                    "tie_embeddings": True,
                },
                GPTConfig,
                GPTLanguageModel,
            ),
            (
                {
                    "model_type": "lstm",
                    "vocab_size": 32,
                    "embedding_dim": 8,
                    "hidden_size": 12,
                    "num_layers": 1,
                    "dropout": 0.0,
                },
                LSTMConfig,
                LSTMLanguageModel,
            ),
        )
        sample = torch.tensor([[0, 4, 5, 1, 2]])
        for config, config_class, model_class in cases:
            with self.subTest(model=config["model_type"]), tempfile.TemporaryDirectory() as folder:
                original = dict(config)
                path = Path(folder) / "model.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                torch.manual_seed(42)
                expected = model_class(config_class(**{k: v for k, v in config.items() if k != "model_type"})).eval()
                for factory, argument in ((create_model, config), (build_model, path)):
                    torch.manual_seed(42)
                    actual = factory(argument).eval()
                    self.assertEqual(set(expected.state_dict()), set(actual.state_dict()))
                    for name, value in expected.state_dict().items():
                        torch.testing.assert_close(value, actual.state_dict()[name], rtol=0, atol=0)
                    with torch.no_grad():
                        torch.testing.assert_close(expected(sample), actual(sample), rtol=0, atol=0)
                self.assertEqual(config, original)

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

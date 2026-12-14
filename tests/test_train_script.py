"""The from-scratch training script keeps PyTorch defaults unless a config asks for normal initialization."""

import unittest

import torch

from scripts.train import build_model, check_contract

CONFIG = {
    "model_type": "gpt",
    "vocab_size": 64,
    "context_length": 16,
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 32,
    "dropout": 0.1,
    "pad_token_id": 2,
}
LSTM = {
    "model_type": "lstm",
    "vocab_size": 64,
    "embedding_dim": 8,
    "hidden_size": 8,
    "num_layers": 1,
    "dropout": 0.1,
    "pad_token_id": 2,
}


def manifest(context):
    return {
        "tokenizer": {"vocab_size": 64, "special_token_ids": {"<pad>": 2}},
        "batch_contract": {"context_length": context},
    }


class ContractTests(unittest.TestCase):
    def test_gpt_context_must_match_the_manifest(self):
        check_contract(CONFIG, manifest(16))
        check_contract({key: value for key, value in CONFIG.items() if key != "context_length"}, manifest(128))
        with self.assertRaises(ValueError):
            check_contract(CONFIG, manifest(256))

    def test_lstm_reads_any_window_length(self):
        check_contract(LSTM, manifest(128))
        check_contract(LSTM, manifest(256))

    def test_tokenizer_must_match(self):
        with self.assertRaises(ValueError):
            check_contract({**LSTM, "vocab_size": 65}, manifest(256))
        with self.assertRaises(ValueError):
            check_contract({**CONFIG, "pad_token_id": 0}, manifest(16))


class BuildModelTests(unittest.TestCase):
    def test_default_and_normal(self):
        torch.manual_seed(0)
        default = build_model(CONFIG)
        self.assertGreater(default.token_embedding.weight.std().item(), 0.5)
        torch.manual_seed(0)
        normal = build_model({**CONFIG, "tie_embeddings": True}, "normal")
        self.assertLess(normal.token_embedding.weight.std().item(), 0.05)
        self.assertIs(normal.lm_head.weight, normal.token_embedding.weight)
        self.assertTrue(torch.all(normal.token_embedding.weight[2] == 0))

    def test_resume_keeps_layer_defaults(self):
        torch.manual_seed(0)
        model = build_model(CONFIG, "normal", resume="last.pt")
        self.assertGreater(model.token_embedding.weight.std().item(), 0.5)

    def test_unknown_or_unsupported(self):
        with self.assertRaises(ValueError):
            build_model(CONFIG, "xavier")
        with self.assertRaises(ValueError):
            build_model({"model_type": "lstm"}, "normal")


if __name__ == "__main__":
    unittest.main()

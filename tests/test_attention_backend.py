"""Optional optimized attention must preserve the causal computation and resume."""

import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import torch
from models.gpt import GPTConfig, GPTLanguageModel
from data.next_token_loader import build_dataloader
from tests.test_training import TinyDataset
from train.common import seed_everything
from train.trainer import TrainConfig, train_model
from scripts.training.train_quality import initialize


class AttentionBackendTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(27)

    def test_sdpa_matches_manual_logits_gradients_and_causality(self):
        cfg = GPTConfig(vocab_size=16, context_length=8, n_layer=2, n_head=2, n_embd=16, dropout=0)
        manual = GPTLanguageModel(cfg).double()
        optimized = GPTLanguageModel(replace(cfg, attention_backend='sdpa')).double()
        optimized.load_state_dict(manual.state_dict())
        x = torch.tensor([[0, 3, 4, 5, 6, 7]])
        a, b = manual(x), optimized(x)
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
        a.square().mean().backward()
        b.square().mean().backward()
        for pa, pb in zip(manual.parameters(), optimized.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-8, atol=1e-10)
        changed = x.clone()
        changed[:, 3:] = 9
        torch.testing.assert_close(optimized(x)[:, :3], optimized(changed)[:, :3], rtol=0, atol=0)

    def test_eval_has_no_dropout_or_rng_consumption(self):
        cfg = GPTConfig(
            vocab_size=16, context_length=8, n_layer=1, n_head=2, n_embd=8, dropout=0.5, attention_backend='sdpa'
        )
        model = GPTLanguageModel(cfg).eval()
        x = torch.tensor([[0, 3, 4]])
        before = torch.get_rng_state().clone()
        a = model(x)
        b = model(x)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_warm_start_allows_only_implementation_change(self):
        config = dict(
            model_type='gpt',
            vocab_size=16,
            context_length=8,
            n_layer=1,
            n_head=2,
            n_embd=8,
            dropout=0.0,
            pad_token_id=2,
        )
        old = GPTLanguageModel(GPTConfig(**{k: v for k, v in config.items() if k != 'model_type'}))
        saved = dict(model_config=config, model=old.state_dict())
        new = initialize(saved, {**config, 'attention_backend': 'sdpa'})
        for k, v in old.state_dict().items():
            self.assertTrue(torch.equal(v, new.state_dict()[k]))
        with self.assertRaisesRegex(ValueError, 'architecture'):
            initialize(saved, {**config, 'attention_backend': 'sdpa', 'n_embd': 16})
        with self.assertRaisesRegex(ValueError, 'attention_backend'):
            initialize(saved, {**config, 'attention_backend': 'invalid'})

    def test_dropout_resume_remains_exact_with_sdpa(self):
        cfg = TrainConfig(
            epochs=2,
            batch_size=2,
            grad_accumulation=2,
            device='cpu',
            eval_every=2,
            checkpoint_every=2,
            dynamic_padding=True,
            loss_reduction='sequence_mean',
            seed=13,
        )
        model = GPTLanguageModel(
            GPTConfig(
                vocab_size=8, context_length=4, n_layer=1, n_head=2, n_embd=8, dropout=0.1, attention_backend='sdpa'
            )
        )
        a, b = copy.deepcopy(model), copy.deepcopy(model)
        data = TinyDataset()
        val = build_dataloader(TinyDataset('val'), 3, dynamic_padding=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_everything(17)
            train_model(a, data, val, cfg, root / 'full', {}, {})
            seed_everything(17)
            train_model(b, data, val, cfg, root / 'part', {}, {}, stop_after_steps=2)
            seed_everything(999)
            train_model(b, data, val, cfg, root / 'part', {}, {}, resume=root / 'part/last.pt')
            for pa, pb in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(pa, pb, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()

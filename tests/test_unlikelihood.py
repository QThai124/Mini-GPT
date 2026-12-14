import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from data.next_token_loader import build_dataloader
from tests.test_training import TinyDataset
from train.checkpoint import load_checkpoint
from train.common import seed_everything
from train.trainer import TrainConfig, train_model
from train.unlikelihood import repeated_ngram_mask, unlikelihood_loss, greedy_training_continuations, sequence_penalty
from models.gpt import GPTConfig, GPTLanguageModel


class RepeatingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(context_length=8)
        self.scores = nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]))
        self.dropout = nn.Dropout(0.2)

    def forward(self, ids):
        return self.dropout(self.scores).expand(*ids.shape, -1)


class UnlikelihoodTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.special = {'<bos>': 0, '<eos>': 1, '<pad>': 2}

    def test_marks_only_later_nonoverlapping_ngram(self):
        self.assertEqual(repeated_ngram_mask([3, 4, 5, 3, 4, 5], 3), [False] * 3 + [True] * 3)
        self.assertEqual(repeated_ngram_mask([3, 3, 3], 2), [False] * 3)
        self.assertEqual(repeated_ngram_mask([3, 3, 3, 3], 2), [False, False, True, True])
        self.assertEqual(repeated_ngram_mask([3, 4, 5, 6], 2), [False] * 4)
        with self.assertRaises(ValueError):
            repeated_ngram_mask([3], 0)

    def test_loss_and_gradient_reduce_only_selected_negative_probability(self):
        logits = torch.zeros(1, 2, 3, requires_grad=True)
        loss, count = unlikelihood_loss(logits, torch.tensor([[1, 2]]), torch.tensor([[True, False]]))
        self.assertEqual(count, 1)
        self.assertAlmostEqual(loss.item(), -math.log(2 / 3), places=6)
        loss.backward()
        self.assertGreater(logits.grad[0, 0, 1].item(), 0)
        self.assertLess(logits.grad[0, 0, 0].item(), 0)
        self.assertTrue((logits.grad[0, 1] == 0).all())

    def test_saturated_probability_has_finite_nonzero_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            logits = torch.tensor([[[1000.0, -1000.0, -1000.0]]], dtype=dtype, requires_grad=True)
            loss, _ = unlikelihood_loss(logits, torch.tensor([[0]]), torch.tensor([[True]]))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertGreater(logits.grad[0, 0, 0].item(), 0.9)

    def test_empty_mask_has_zero_gradient_and_ignores_unscored_labels(self):
        logits = torch.randn(2, 3, 8, requires_grad=True)
        loss, count = unlikelihood_loss(logits, torch.full((2, 3), -100), torch.zeros(2, 3, dtype=torch.bool))
        self.assertEqual(count, 0)
        loss.backward()
        self.assertTrue((logits.grad == 0).all())

    def test_prefix_filter_eos_stop_and_training_mode_restore(self):
        model = RepeatingModel().train()
        ids = torch.tensor([[0, 4, 5], [0, 1, 2], [0, 2, 2], [4, 0, 5]])
        sequence, lengths = greedy_training_continuations(
            model, ids, prefix_length=2, continuation_length=3, batch_size=4, special_ids=self.special
        )
        self.assertEqual(sequence.tolist(), [[0, 4, 3, 3, 3]])
        self.assertEqual(lengths, [5])
        self.assertTrue(model.training)
        with torch.no_grad():
            model.scores[1] = 10
        sequence, lengths = greedy_training_continuations(
            model, ids, prefix_length=2, continuation_length=3, batch_size=4, special_ids=self.special
        )
        self.assertEqual(sequence.tolist(), [[0, 4, 1]])
        self.assertEqual(lengths, [3])
        with self.assertRaises(ValueError):
            greedy_training_continuations(
                model, ids, prefix_length=7, continuation_length=3, batch_size=1, special_ids=self.special
            )

    def test_penalty_has_real_gradient_and_does_not_penalize_prefix_copy(self):
        model = RepeatingModel().train()
        model.dropout.p = 0
        loss, counts = sequence_penalty(
            model,
            torch.tensor([[0, 3, 3]]),
            prefix_length=2,
            continuation_length=4,
            batch_size=1,
            ngram_size=2,
            special_ids=self.special,
        )
        self.assertEqual(counts, dict(prefixes=1, generated_tokens=4, negative_tokens=2))
        loss.backward()
        self.assertGreater(model.scores.grad[3].item(), 0)
        self.assertTrue(model.training)
        loss, counts = sequence_penalty(
            model,
            torch.tensor([[0, 3, 3]]),
            prefix_length=2,
            continuation_length=2,
            batch_size=1,
            ngram_size=2,
            special_ids=self.special,
        )
        self.assertIsNone(loss)
        self.assertEqual(counts['negative_tokens'], 0)

    def test_negative_generation_and_gradient_pass_use_distinct_modes(self):
        class RecordingModel(RepeatingModel):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.dropout.p = 0

            def forward(self, ids):
                self.calls.append((self.training, torch.is_grad_enabled()))
                return super().forward(ids)

        for training in (True, False):
            model = RecordingModel().train(training)
            loss, _ = sequence_penalty(
                model,
                torch.tensor([[0, 4]]),
                prefix_length=2,
                continuation_length=4,
                batch_size=1,
                ngram_size=2,
                special_ids=self.special,
            )
            self.assertEqual(model.calls[:-1], [(False, False)] * 4)
            self.assertEqual(model.calls[-1], (training, True))
            self.assertEqual(model.training, training)
            loss.backward()
            self.assertGreater(model.scores.grad[3].item(), 0)

    def test_resume_preserves_auxiliary_updates_and_dropout_rng(self):
        data = TinyDataset(count=8)
        val = build_dataloader(TinyDataset('val'), 4)
        config = TrainConfig(
            epochs=3,
            batch_size=2,
            max_steps=8,
            eval_every=4,
            checkpoint_every=4,
            warmup_steps=1,
            device='cpu',
            seed=97,
            unlikelihood_weight=0.5,
            unlikelihood_every=2,
            unlikelihood_prefix_length=1,
            unlikelihood_continuation_length=3,
            unlikelihood_ngram_size=1,
            unlikelihood_batch_size=2,
        )
        model_config = dict(model_type='gpt', context_length=4)
        first, second = RepeatingModel(), RepeatingModel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_everything(5)
            train_model(first, data, val, config, root / 'full', {}, model_config)
            seed_everything(5)
            train_model(second, data, val, config, root / 'resumed', {}, model_config, stop_after_steps=3)
            seed_everything(93)
            train_model(second, data, val, config, root / 'resumed', {}, model_config, resume=root / 'resumed/last.pt')
            torch.testing.assert_close(first.scores, second.scores, rtol=0, atol=0)
            events = [
                [json.loads(line) for line in (root / name / 'metrics.jsonl').read_text().splitlines()]
                for name in ('full', 'resumed')
            ]
            self.assertEqual([r['train'] for r in events[0]], [r['train'] for r in events[1]])
            self.assertEqual([r.get('unlikelihood') for r in events[0]], [r.get('unlikelihood') for r in events[1]])
            self.assertGreater(sum(r.get('unlikelihood', {}).get('negative_tokens', 0) for r in events[0]), 0)
            a, b = [load_checkpoint(root / name / 'last.pt') for name in ('full', 'resumed')]
            for key, values in a['optimizer']['state'].items():
                for name, value in values.items():
                    torch.testing.assert_close(value, b['optimizer']['state'][key][name], rtol=0, atol=0)

    def test_disabled_default_and_configuration_guards(self):
        self.assertEqual(TrainConfig().unlikelihood_weight, 0)
        with self.assertRaises(ValueError):
            TrainConfig(unlikelihood_weight=-1)
        with self.assertRaises(ValueError):
            TrainConfig(unlikelihood_every=True)
        with self.assertRaises(ValueError):
            TrainConfig(unlikelihood_weight=1, loss_reduction='sequence_mean')

    def _actual_gpt_penalty(self, device, autocast=False):
        model = (
            GPTLanguageModel(
                GPTConfig(
                    vocab_size=16,
                    context_length=8,
                    n_layer=1,
                    n_head=4,
                    n_embd=32,
                    dropout=0.1,
                    attention_backend='sdpa',
                )
            )
            .to(device)
            .train()
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.final_norm.bias.fill_(1)
            model.lm_head.weight[3].fill_(1)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
            loss, counts = sequence_penalty(
                model,
                torch.tensor([[0, 5], [0, 6]], device=device),
                prefix_length=2,
                continuation_length=6,
                batch_size=2,
                ngram_size=2,
                special_ids=self.special,
            )
        self.assertEqual(counts, dict(prefixes=2, generated_tokens=12, negative_tokens=8))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(model.training)
        self.assertIsNotNone(model.lm_head.weight.grad)
        self.assertTrue(torch.isfinite(model.lm_head.weight.grad).all())
        self.assertGreater(model.lm_head.weight.grad[3].sum().item(), 0)

    def test_actual_gpt_penalty_backward_on_cpu(self):
        self._actual_gpt_penalty('cpu')

    def test_actual_gpt_penalty_backward_cpu_bf16(self):
        self._actual_gpt_penalty('cpu', autocast=True)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_actual_gpt_penalty_backward_cuda_bf16(self):
        self._actual_gpt_penalty('cuda', autocast=True)


if __name__ == '__main__':
    unittest.main()

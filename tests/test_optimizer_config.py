"""Optimizer ablations must affect updates and survive exact checkpoint resume."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from data.next_token_loader import build_dataloader
from evaluate.metrics import token_loss
from tests.test_training import TinyDataset
from train.checkpoint import load_checkpoint
from train.common import seed_everything
from train.trainer import TrainConfig, epoch_loader, learning_rate, train_model


class OptimizerConfigTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(19362)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = TinyDataset(count=7)
        self.val = build_dataloader(TinyDataset('val'), 3)

    def test_invalid_betas_rejected(self):
        for name in ('adam_beta1', 'adam_beta2'):
            for value in (True, False, -0.1, 1, 1.1, float('nan'), float('inf'), '0.95', None):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    TrainConfig(**{name: value})

    def test_default_and_custom_updates_match_direct_adamw(self):
        template = nn.Sequential(nn.Embedding(8, 6), nn.Linear(6, 8))
        endings = []
        for beta2 in (0.999, 0.95):
            config = TrainConfig(
                epochs=1,
                batch_size=2,
                learning_rate=0.01,
                warmup_steps=0,
                clip_norm=1e6,
                device='cpu',
                adam_beta2=beta2,
            )
            actual, reference = copy.deepcopy(template), copy.deepcopy(template)
            optimizer_args = {} if beta2 == 0.999 else {'betas': (0.9, beta2)}
            optimizer = torch.optim.AdamW(
                reference.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, **optimizer_args
            )
            batches = list(epoch_loader(self.data, config, 0, 0))
            for step, batch in enumerate(batches):
                for group in optimizer.param_groups:
                    group['lr'] = learning_rate(step, len(batches), config)
                optimizer.zero_grad(set_to_none=True)
                nll, count = token_loss(reference(batch['input_ids']), batch['targets'])
                (nll / count).backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), config.clip_norm, error_if_nonfinite=True)
                optimizer.step()
            directory = self.root / str(beta2)
            train_model(actual, self.data, self.val, config, directory, {}, {})
            for left, right in zip(actual.parameters(), reference.parameters()):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            saved = load_checkpoint(directory / 'last.pt')
            self.assertEqual(saved['train_config']['adam_beta2'], beta2)
            self.assertEqual(saved['optimizer']['param_groups'][0]['betas'], (0.9, beta2))
            endings.append(copy.deepcopy(actual.state_dict()))
        self.assertTrue(any(not torch.equal(endings[0][k], endings[1][k]) for k in endings[0]))

    def test_custom_beta_resume_exact_and_rejects_changed_beta(self):
        config = TrainConfig(
            epochs=2,
            batch_size=2,
            grad_accumulation=2,
            warmup_steps=1,
            device='cpu',
            eval_every=2,
            checkpoint_every=2,
            adam_beta2=0.95,
        )
        template = nn.Sequential(nn.Embedding(8, 6), nn.Dropout(0.2), nn.Linear(6, 8))
        full, paused = copy.deepcopy(template), copy.deepcopy(template)
        seed_everything(82)
        train_model(full, self.data, self.val, config, self.root / 'full', {}, {})
        seed_everything(82)
        train_model(paused, self.data, self.val, config, self.root / 'resumed', {}, {}, stop_after_steps=1)
        checkpoint = self.root / 'resumed/last.pt'
        with self.assertRaisesRegex(ValueError, 'Resume config'):
            train_model(
                paused,
                self.data,
                self.val,
                replace(config, adam_beta2=0.999),
                checkpoint.parent,
                {},
                {},
                resume=checkpoint,
            )
        seed_everything(999)
        train_model(paused, self.data, self.val, config, checkpoint.parent, {}, {}, resume=checkpoint)
        first, second = (load_checkpoint(self.root / part / 'last.pt') for part in ('full', 'resumed'))
        for key in first['model']:
            torch.testing.assert_close(first['model'][key], second['model'][key], rtol=0, atol=0)
        for param, state in first['optimizer']['state'].items():
            for key, value in state.items():
                torch.testing.assert_close(value, second['optimizer']['state'][param][key], rtol=0, atol=0)
        records = [
            [json.loads(line)['train'] for line in (self.root / part / 'metrics.jsonl').read_text().splitlines()]
            for part in ('full', 'resumed')
        ]
        self.assertEqual(*records)


if __name__ == '__main__':
    unittest.main()

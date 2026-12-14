"""W2 protocol guards and validation-only LR tie breaking."""

import unittest
from scripts.training.train_luc_bat import choose_lr, settings


class W2TrainingTests(unittest.TestCase):
    def test_cpu_cannot_silently_become_formal_result(self):
        with self.assertRaisesRegex(ValueError, 'CUDA BF16'):
            settings(0.001, 1201, device='cpu')
        self.assertEqual(settings(0.001, 1201, pilot=True, device='cpu').precision, 'fp32')
        self.assertEqual(settings(0.001, 1201).precision, 'bf16')

    def test_lr_uses_global_minimum_then_smaller_near_tie(self):
        rows = [
            {'learning_rate': lr, 'best_val_nll': loss}
            for lr, loss in ((0.0003, 3.0015), (0.001, 3.0007), (0.003, 3.0))
        ]
        self.assertEqual(choose_lr(rows)['learning_rate'], 0.001)
        rows[0]['best_val_nll'] = 3.0009
        self.assertEqual(choose_lr(rows)['learning_rate'], 0.0003)
        with self.assertRaises(ValueError):
            choose_lr(rows[:2])

    def test_frozen_budget_and_validation_frequency(self):
        cfg = settings(0.0003, 1202)
        self.assertEqual((cfg.epochs, cfg.batch_size, cfg.grad_accumulation), (20, 16, 1))
        self.assertEqual((cfg.eval_every, cfg.warmup_steps, cfg.max_steps), (41, 41, None))
        self.assertTrue(cfg.dynamic_padding)
        self.assertFalse(cfg.cudnn_enabled)


if __name__ == '__main__':
    unittest.main()

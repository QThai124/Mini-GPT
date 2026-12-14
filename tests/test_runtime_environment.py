"""Prevent a late workspace change after inference has initialized CUDA."""

import os
import unittest
from unittest.mock import patch

import torch

from train.runtime import prepare_cuda_environment, configure_runtime
from train.trainer import TrainConfig, train_model


class WorkspaceEnvironmentTests(unittest.TestCase):
    def test_first_use_sets_policy_without_initializing_cuda(self):
        with patch.dict(os.environ, {}, clear=True), patch('torch.cuda.is_initialized', return_value=False):
            self.assertEqual(prepare_cuda_environment(), ':4096:8')
            self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')

    def test_late_missing_policy_rejects_without_changing_environment(self):
        with patch.dict(os.environ, {}, clear=True), patch('torch.cuda.is_initialized', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'Restart this process'):
                prepare_cuda_environment()
            self.assertNotIn('CUBLAS_WORKSPACE_CONFIG', os.environ)

    def test_explicit_policy_is_preserved(self):
        for value in (':4096:8', ':16:8'):
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': value}, clear=True):
                with patch('torch.cuda.is_initialized', return_value=True):
                    self.assertEqual(prepare_cuda_environment(), value)
                    self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], value)

    def test_invalid_deterministic_policy_still_fails(self):
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':0:0'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'Deterministic CUDA requires'):
                configure_runtime(TrainConfig(), torch.nn.Linear(2, 2), torch.device('cuda'))

    def test_trainer_prepares_before_capability_query(self):
        events = []

        def prepare():
            events.append('prepare')

        def capability():
            self.assertEqual(events, ['prepare'])
            return False

        with patch('train.trainer.resolve_device', return_value=torch.device('cuda')):
            with patch('train.trainer.prepare_cuda_environment', side_effect=prepare):
                with patch('torch.cuda.is_bf16_supported', side_effect=capability):
                    with self.assertRaisesRegex(ValueError, 'BF16 training requires'):
                        train_model(None, None, None, TrainConfig(precision='bf16'), None, None, None)


if __name__ == '__main__':
    unittest.main()

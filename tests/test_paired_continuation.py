import copy
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from data.matched_replay_dataset import MatchedReplayDataset
from data.next_token_loader import build_dataloader
from train.common import create_model, seed_everything, write_json
from train.paired_continuation import ObservedMixture, checked_file, validate_contract, verify_resume
from train.trainer import TrainConfig, train_model


class Blocks:
    context_length = 4
    ignore_index = -100
    special_token_ids = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
    vocab_size = 16
    split = 'train'

    def __init__(self, size, offset=3):
        self.size, self.offset = size, offset
        self.target_count = size * self.context_length

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        tokens = torch.tensor([0, self.offset + index % 3, 7, 8, 1])
        return {'input_ids': tokens[:-1], 'targets': tokens[1:]}


def contract():
    return {
        'schema': 1,
        'mode': 'mechanism_pilot',
        'source_every': 16,
        'source_manifests': {'control': {}, 'candidate': {}},
        'data_selection_seed': 19413,
        'model': {'context_length': 256},
        'train': asdict(
            TrainConfig(epochs=1, batch_size=32, grad_accumulation=1, max_steps=8, device='cpu', precision='fp32')
        ),
    }


class PairedContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_explicit_source_ratio_and_complete_budget_required(self):
        self.assertEqual(validate_contract(contract()).max_steps, 8)
        for ratio in (None, 4, True, 16.0):
            c = contract()
            c['source_every'] = ratio
            with self.assertRaisesRegex(ValueError, 'source_every'):
                validate_contract(c)
        c = contract()
        del c['source_every']
        with self.assertRaisesRegex(ValueError, 'source_every'):
            validate_contract(c)
        for key, value in [('epochs', 2), ('batch_size', 16), ('grad_accumulation', 2)]:
            c = contract()
            c['train'][key] = value
            with self.assertRaises(ValueError):
                validate_contract(c)

    def test_pilot_cannot_silently_become_quality_training(self):
        c = contract()
        c['train']['max_steps'] = 128
        with self.assertRaisesRegex(ValueError, 'bounded'):
            validate_contract(c)
        c['mode'] = 'quality_run'
        with self.assertRaisesRegex(ValueError, 'admitted'):
            validate_contract(c)
        c['admission'] = {'path': 'reviewed.json', 'sha256': 'pending'}
        self.assertEqual(validate_contract(c).max_steps, 128)
        c['train']['unlikelihood_weight'] = 0.1
        with self.assertRaisesRegex(ValueError, 'objective'):
            validate_contract(c)

    def test_locked_files_reject_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'input.json'
            p.write_bytes(b'original')
            record = {'path': 'input.json', 'sha256': hashlib.sha256(b'original').hexdigest()}
            self.assertEqual(checked_file(tmp, record), p)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                checked_file(tmp, record)

    def test_sixteenth_source_dose_and_actual_order_with_unequal_pools(self):
        cfg = TrainConfig(epochs=1, batch_size=32, max_steps=8, seed=19411, device='cpu')
        left = MatchedReplayDataset(Blocks(1000), Blocks(130, 5), total_blocks=256, seed=19413, source_every=16)
        right = MatchedReplayDataset(Blocks(1000), Blocks(71, 9), total_blocks=256, seed=19413, source_every=16)
        self.assertEqual(left.replay_plan_sha256, right.replay_plan_sha256)
        order = torch.randperm(256, generator=torch.Generator().manual_seed(cfg.seed)).tolist()
        a, b = ObservedMixture(left), ObservedMixture(right)
        for index in order:
            x, y = a[index], b[index]
            if left.plan[index][0] == 'replay':
                self.assertTrue(torch.equal(x['targets'], y['targets']))
        for observed in (a, b):
            report = observed.receipt(cfg, 0, 8)
            self.assertEqual(
                (report['source_targets'], report['replay_targets'], report['total_targets']), (64, 960, 1024)
            )
        a.observed_indices[0], a.observed_indices[1] = a.observed_indices[1], a.observed_indices[0]
        with self.assertRaisesRegex(ValueError, 'Observed training order'):
            a.receipt(cfg, 0, 8)

    def test_partial_accounting_and_resume_match_full_training(self):
        cfg = TrainConfig(
            epochs=1,
            batch_size=32,
            max_steps=8,
            warmup_steps=3,
            seed=17,
            device='cpu',
            eval_every=8,
            checkpoint_every=8,
        )
        mc = {
            'model_type': 'gpt',
            'vocab_size': 16,
            'context_length': 4,
            'n_layer': 2,
            'n_head': 2,
            'n_embd': 16,
            'dropout': 0.1,
            'pad_token_id': 2,
        }
        seed_everything(19)
        initial = create_model(mc)
        mixture = MatchedReplayDataset(Blocks(1000), Blocks(71, 9), total_blocks=256, seed=29, source_every=16)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            def run(name, start, stop=None, resume=False):
                seed_everything(31 if not resume else 999)
                observed = ObservedMixture(mixture)
                result = train_model(
                    copy.deepcopy(initial),
                    observed,
                    build_dataloader(Blocks(7), batch_size=3),
                    cfg,
                    base / name,
                    {'purpose': 'mechanism-test'},
                    mc,
                    resume=base / name / 'last.pt' if resume else None,
                    stop_after_steps=stop,
                )
                end = result['state']['step']
                write_json(base / name / f'consumed-{start:04d}-{end:04d}.json', observed.receipt(cfg, start, end))

            run('full', 0)
            run('resumed', 0, 3)
            run('resumed', 3, resume=True)
            result = verify_resume(base / 'full', base / 'resumed')
            self.assertTrue(all(result['checks'].values()))
            self.assertEqual((result['targets'], result['source_targets'], result['replay_targets']), (1024, 64, 960))
            self.assertFalse(result['quality_improvement_claim'])


if __name__ == '__main__':
    unittest.main()

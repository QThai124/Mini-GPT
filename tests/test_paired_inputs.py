import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer

from data.vi_tokenizer import train_tokenizer, encode_document
from train.common import file_hash, write_json
from train.paired_continuation import load_contract, paired_data, run_arm, validate_contract, validate_design
from train.trainer import TrainConfig


class PairedInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        text = 'a b ' * 600
        tokenizer = train_tokenizer([text])
        tokenizer.save(str(self.root / 'tokenizer.json'))
        self.tokenizer = tokenizer
        special = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
        (self.root / 'train.jsonl').write_text(json.dumps({'id': 'fixture', 'text': text}) + '\n', encoding='utf8')
        manifest = {
            'tokenizer': {
                'file': 'tokenizer.json',
                'sha256': file_hash(self.root / 'tokenizer.json'),
                'vocab_size': tokenizer.get_vocab_size(),
                'special_token_ids': special,
            },
            'batch_contract': {'context_length': 256, 'target_ignore_index': -100},
            'split': {
                'files': {
                    'train': {
                        'file': 'train.jsonl',
                        'sha256': file_hash(self.root / 'train.jsonl'),
                        'articles': 1,
                        'expected_targets_with_eos': len(encode_document(tokenizer, text, special)) - 1,
                    }
                }
            },
        }
        for name in ('replay', 'control', 'candidate'):
            write_json(self.root / f'{name}.json', manifest)
        model = {
            'model_type': 'gpt',
            'vocab_size': tokenizer.get_vocab_size(),
            'context_length': 256,
            'n_layer': 2,
            'n_head': 2,
            'n_embd': 16,
            'dropout': 0.1,
            'pad_token_id': 2,
        }
        settings = TrainConfig(
            epochs=1,
            batch_size=32,
            max_steps=8,
            learning_rate=6e-5,
            warmup_steps=16,
            min_lr_ratio=1,
            seed=19411,
            device='cpu',
        )
        self.design = {
            'launch_allowed': False,
            'tokenizer_sha256': manifest['tokenizer']['sha256'],
            'model': model,
            'common_settings': {
                **{
                    key: getattr(settings, key)
                    for key in (
                        'learning_rate',
                        'warmup_steps',
                        'min_lr_ratio',
                        'weight_decay',
                        'clip_norm',
                        'batch_size',
                        'grad_accumulation',
                        'epochs',
                        'deterministic',
                    )
                },
                'betas': [0.9, 0.999],
                'tf32': False,
                'precision': 'bf16',
                'updates': 128,
                'source_every': 16,
                'training_seed': 19411,
                'second_training_seed': 19421,
                'data_selection_seed': 19413,
                'context': 256,
                'dropout': 0.1,
                'optimizer': 'AdamW',
                'post_initialization_seed_offset': 1,
                'fresh_optimizer_for_both': True,
                'parent_weights_identical': True,
                'total_target_presentations_per_arm': 1048576,
                'source_target_presentations_per_arm': 65536,
                'replay_target_presentations_per_arm': 983040,
            },
        }
        write_json(self.root / 'design.json', self.design)
        write_json(self.root / 'fixture.json', {'fixture_only': True})
        self.contract = {
            'schema': 1,
            'mode': 'mechanism_pilot',
            'source_every': 16,
            'data_selection_seed': 19413,
            'model': model,
            'train': asdict(settings),
            'replay_manifest': self.record('replay.json'),
            'source_manifests': {name: self.record(f'{name}.json') for name in ('control', 'candidate')},
            'parent': self.record('fixture.json'),
            'design': self.record('design.json'),
            'evaluation': {'development': self.record('fixture.json')},
            'source_sha256': 'fixture-source',
        }

    def record(self, name):
        return {'path': name, 'sha256': file_hash(self.root / name)}

    def load(self):
        write_json(self.root / 'contract.json', self.contract)
        with patch('train.paired_continuation.source_provenance', return_value={'source_sha256': 'fixture-source'}):
            return load_contract(self.root, self.root / 'contract.json')

    def quality(self):
        self.contract['mode'] = 'quality_run'
        self.contract['train'].update(max_steps=128, precision='bf16', device='cuda')
        self.design['launch_allowed'] = True
        write_json(self.root / 'design.json', self.design)
        self.contract['design'] = self.record('design.json')
        write_json(
            self.root / 'admission.json',
            {
                'schema': 'matched-source-admission-v1',
                'status': 'reviewed_for_quality_comparison',
                'reviewer': 'fixture',
                'evidence': [self.record('fixture.json')],
                'design_sha256': self.contract['design']['sha256'],
                'source_manifest_sha256': {
                    name: item['sha256'] for name, item in self.contract['source_manifests'].items()
                },
                'replay_manifest_sha256': self.contract['replay_manifest']['sha256'],
            },
        )
        self.contract['admission'] = self.record('admission.json')

    def test_cpu_pilot_and_both_quality_seeds_accept_locked_settings(self):
        self.assertEqual(self.load()[1].max_steps, 8)
        pools = paired_data(self.root, self.contract)
        self.assertEqual(pools['control'].replay_plan_sha256, pools['candidate'].replay_plan_sha256)
        self.assertEqual(pools['candidate'].target_count, 65536)
        self.quality()
        for seed in (19411, 19421):
            self.contract['train']['seed'] = seed
            self.assertEqual(self.load()[1].seed, seed)

    def test_changed_token_ids_rejected_before_dataset_construction(self):
        changed = json.loads(self.tokenizer.to_str())
        vocab = changed['model']['vocab']
        used = list(dict.fromkeys(self.tokenizer.encode('a b ' * 600).ids))
        names = {index: token for token, index in vocab.items()}
        left, right = names[used[0]], names[used[1]]
        vocab[left], vocab[right] = vocab[right], vocab[left]
        other = Tokenizer.from_str(json.dumps(changed))
        self.assertEqual(other.get_vocab_size(), self.tokenizer.get_vocab_size())
        self.assertNotEqual(other.encode('a b ').ids, self.tokenizer.encode('a b ').ids)
        other.save(str(self.root / 'other.json'))
        manifest = json.loads((self.root / 'candidate.json').read_text())
        manifest['tokenizer'].update(file='other.json', sha256=file_hash(self.root / 'other.json'))
        write_json(self.root / 'candidate.json', manifest)
        self.contract['source_manifests']['candidate'] = self.record('candidate.json')
        with patch('train.paired_continuation.PackedContinuationDataset') as dataset:
            with self.assertRaisesRegex(ValueError, 'candidate tokenizer differs'):
                paired_data(self.root, self.contract)
            dataset.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'candidate tokenizer differs'):
            self.load()

    def test_same_tokenizer_bytes_at_another_path_are_allowed(self):
        (self.root / 'copy.json').write_bytes((self.root / 'tokenizer.json').read_bytes())
        manifest = json.loads((self.root / 'candidate.json').read_text())
        manifest['tokenizer']['file'] = 'copy.json'
        write_json(self.root / 'candidate.json', manifest)
        self.contract['source_manifests']['candidate'] = self.record('candidate.json')
        self.load()

    def test_mutated_manifest_or_tokenizer_file_is_rejected(self):
        (self.root / 'candidate.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.load()
        write_json(self.root / 'candidate.json', json.loads((self.root / 'control.json').read_text()))
        self.contract['source_manifests']['candidate'] = self.record('candidate.json')
        (self.root / 'tokenizer.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.load()

    def test_invalid_batch_contract_or_model_dimensions_are_rejected(self):
        baseline = json.loads((self.root / 'candidate.json').read_text())
        cases = [
            ('batch_contract', 'context_length', 128),
            ('batch_contract', 'target_ignore_index', 0),
            ('batch_contract', 'padding_side', 'left'),
            ('tokenizer', 'vocab_size', 8192),
        ]
        for section, key, value in cases:
            with self.subTest(key=key):
                manifest = copy.deepcopy(baseline)
                manifest[section][key] = value
                write_json(self.root / 'candidate.json', manifest)
                self.contract['source_manifests']['candidate'] = self.record('candidate.json')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    self.load()

    def test_changed_training_settings_rejected_despite_valid_design_hash(self):
        self.quality()
        original = copy.deepcopy(self.contract['train'])
        cases = {
            'learning_rate': 0.01,
            'warmup_steps': 8,
            'min_lr_ratio': 0.1,
            'weight_decay': 0.2,
            'adam_beta1': 0.8,
            'adam_beta2': 0.99,
            'clip_norm': 2.0,
            'seed': 99,
            'deterministic': False,
            'allow_tf32': True,
            'precision': 'fp32',
        }
        for key, value in cases.items():
            with self.subTest(key=key):
                self.contract['train'] = {**original, key: value}
                with self.assertRaisesRegex(ValueError, 'locked design'):
                    self.load()

    def test_design_checks_model_selection_seed_and_complete_budget(self):
        for section, key, value in [
            ('model', 'n_layer', 3),
            ('common_settings', 'data_selection_seed', 1),
            ('common_settings', 'source_target_presentations_per_arm', 1),
            ('common_settings', 'optimizer', 'Adam'),
            ('common_settings', 'post_initialization_seed_offset', 0),
        ]:
            with self.subTest(key=key):
                design = copy.deepcopy(self.design)
                design[section][key] = value
                with self.assertRaisesRegex(ValueError, 'locked design'):
                    validate_design(self.contract, validate_contract(self.contract), design)

    def test_quality_rejects_unapproved_design_and_pilot_keeps_eight_updates(self):
        self.quality()
        self.design['launch_allowed'] = False
        with self.assertRaisesRegex(ValueError, 'launch_allowed'):
            validate_design(self.contract, validate_contract(self.contract), self.design)
        self.contract['mode'] = 'mechanism_pilot'
        with self.assertRaisesRegex(ValueError, 'bounded'):
            validate_contract(self.contract)
        self.contract['train'].update(max_steps=8, device='cuda', precision='fp32')
        with self.assertRaisesRegex(ValueError, 'precision'):
            validate_design(self.contract, validate_contract(self.contract), self.design)

    def test_bad_learning_rate_stops_run_before_parent_load(self):
        self.contract['train']['learning_rate'] = 0.01
        write_json(self.root / 'contract.json', self.contract)
        with patch('train.paired_continuation.load_checkpoint') as parent:
            with self.assertRaisesRegex(ValueError, 'learning_rate'):
                run_arm(self.root, self.root / 'contract.json', 'candidate', self.root / 'run')
            parent.assert_not_called()
        self.assertFalse((self.root / 'run').exists())


if __name__ == '__main__':
    unittest.main()

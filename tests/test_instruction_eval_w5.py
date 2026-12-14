import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from data.build_instruction_eval_w4 import DIVERSE, ROBUSTNESS
from data.build_instruction_eval_w5 import TEMPLATES, lead_passage, old_templates
from scripts.analysis import compare_instruction_w5 as cmp
from train.common import file_hash

SUITES = {'reading_pair': 30, 'reading_lead': 30, 'known': 40, 'pretrain': 40}


class BuilderTests(unittest.TestCase):
    def test_templates_are_new(self):
        self.assertEqual(len(set(TEMPLATES)), 8)
        if not (Path(DIVERSE).exists() and Path(ROBUSTNESS).exists()):
            self.skipTest('earlier instruction data not present')
        self.assertTrue(set(TEMPLATES).isdisjoint(old_templates()))

    def test_lead_passage_is_the_first_paragraph(self):
        text = 'Neon  là nguyên tố (Ne).\nLà khí hiếm.\n\nĐoạn sau.'
        self.assertEqual(lead_passage(text), 'Neon là nguyên tố (Ne).')


class GateTests(unittest.TestCase):
    def write(self, path, data):
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        return Path(path)

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        evaluation = {'test_' + s: {'examples': n} for s, n in SUITES.items()}
        self.manifest = self.write(self.root / 'manifest.json', {'evaluation': evaluation})
        self.paths = {}
        for label in ('A1', 'A2', 'D'):
            self.paths[label] = self.root / f'{label}.pt'
            self.paths[label].write_bytes(label.encode())
        self.expected = {label: file_hash(path) for label, path in self.paths.items()}

    def tearDown(self):
        self.folder.cleanup()

    def lock(self):
        out = self.root / 'lock.json'
        with mock.patch.object(cmp, 'EXPECTED', self.expected):
            cmp.lock(
                Namespace(manifest=self.manifest, checkpoint=[f'{k}={v}' for k, v in self.paths.items()], output=out)
            )
        return out

    def evaluation(self, label, f1, eos=True):
        rows = []
        for suite, n in SUITES.items():
            for i in range(n):
                value = f1[suite] if i % 4 else f1[suite] - 0.1
                rows.append(
                    {
                        'suite': suite,
                        'article_id': f'{suite}{i}',
                        'question_template': 't',
                        'in_v4_train': i % 2 == 0,
                        'prediction': 'X là món ăn.',
                        'response': ' X là một món ăn.',
                        'stop': 'eos' if eos else 'max_tokens',
                        'scores': {
                            'token_f1': value,
                            'exact_match': 0.0,
                            'replacement_characters': 0,
                            'word_trigram_repeat': 0.0,
                        },
                    }
                )
        rows.append(
            {
                'suite': 'unanswerable',
                'article_id': 'u',
                'question_template': 't',
                'in_v4_train': False,
                'prediction': 'Y',
                'response': None,
                'stop': 'eos',
                'scores': None,
            }
        )
        return self.write(
            self.root / f'{label}-{len(list(self.root.iterdir()))}.json',
            {
                'split': 'test',
                'checkpoint_sha256': self.expected[label],
                'manifest_sha256': file_hash(self.manifest),
                'results': rows,
            },
        )

    def compare(self, lock, files):
        out = self.root / f'result-{len(list(self.root.iterdir()))}.json'
        with mock.patch.object(cmp, 'EXPECTED', self.expected):
            cmp.compare(Namespace(lock=lock, eval=[f'{k}={v}' for k, v in files.items()], output=out))
        return json.loads(out.read_text(encoding='utf-8'))

    def test_pass_and_each_failure(self):
        lock = self.lock()
        base = {'reading_pair': 0.8, 'reading_lead': 0.7, 'known': 0.7, 'pretrain': 0.3}
        better = {**base, 'reading_pair': 0.95, 'reading_lead': 0.85}
        files = {
            'A1': self.evaluation('A1', better),
            'A2': self.evaluation('A2', better),
            'D': self.evaluation('D', base),
        }
        result = self.compare(lock, files)
        self.assertTrue(result['gate']['passed'])
        self.assertEqual(result['gate']['deploy'], 'A2')
        self.assertEqual(result['known_by_v4_exposure']['A1']['in_v4_train']['items'], 20)

        worse_known = self.compare(lock, {**files, 'A1': self.evaluation('A1', {**better, 'known': 0.6})})['gate']
        self.assertFalse(worse_known['R2'])
        self.assertTrue(worse_known['by_candidate']['A2']['R2'])
        self.assertFalse(worse_known['passed'])

        no_eos = self.compare(lock, {**files, 'A2': self.evaluation('A2', better, eos=False)})['gate']
        self.assertFalse(no_eos['R4'])
        self.assertIsNone(no_eos['deploy'])

        same = self.compare(lock, {**files, 'A1': self.evaluation('A1', base), 'A2': self.evaluation('A2', base)})[
            'gate'
        ]
        self.assertFalse(same['R1'])
        self.assertTrue(same['R2'] and same['R3'] and same['R1L'])

    def test_lock_rejects_other_checkpoint(self):
        self.paths['A2'].write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.lock()

    def test_compare_rejects_incomplete_evaluation(self):
        lock = self.lock()
        files = {label: self.evaluation(label, {s: 0.5 for s in SUITES}) for label in ('A1', 'A2', 'D')}
        data = json.loads(files['A1'].read_text(encoding='utf-8'))
        data['results'] = [r for r in data['results'] if r['suite'] != 'pretrain' or r['article_id'] != 'pretrain0']
        self.write(files['A1'], data)
        with self.assertRaises(ValueError):
            self.compare(lock, files)


if __name__ == '__main__':
    unittest.main()

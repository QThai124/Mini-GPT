"""Gates G1 and G2 of the lục bát experiment."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.analysis.luc_bat_gates import compare, gates, load

PROMPTS = [f'k{i}' for i in range(12)]


def run(scores, split='test'):
    per_prompt = dict(zip(PROMPTS, scores))
    return {
        'path': 'x',
        'sha256': 'x',
        'checkpoint_sha256': 'x',
        'split': split,
        'split_sha256': split,
        'primary': sum(scores) / len(scores),
        'per_prompt': per_prompt,
    }


class LucBatGateTests(unittest.TestCase):
    def test_g1_passes_only_when_every_seed_is_better(self):
        base = run([0.0] * 12)
        good = [run([1 / 3] * 12), run([2 / 3] * 12)]
        result = gates(base, good, [run([0.0] * 12)] * 2)
        self.assertTrue(result['G1']['passed'])
        self.assertEqual(result['G2']['verdict'], 'better')
        self.assertAlmostEqual(result['G1']['difference'], 0.5)
        mixed = compare([run([1.0] * 6 + [0.0] * 6), run([0.0] * 12)], [run([0.1] * 12)])
        self.assertEqual(mixed['verdict'], 'not_distinguishable')
        self.assertEqual([d > 0 for d in mixed['per_seed_difference']], [True, False])

    def test_g2_worse_and_tie(self):
        worse = compare([run([0.0] * 12)] * 2, [run([1.0] * 12)] * 2)
        self.assertEqual((worse['verdict'], worse['high'] < 0), ('worse', True))
        tie = compare([run([1.0, 0.0] * 6)] * 2, [run([0.0, 1.0] * 6)] * 2)
        self.assertEqual(tie['verdict'], 'not_distinguishable')
        self.assertEqual((tie['resamples'], tie['seed']), (10000, 0))

    def test_inputs_must_match(self):
        with self.assertRaises(ValueError):
            gates(run([0.0] * 12), [run([0.0] * 12, split='val')], [run([0.0] * 12)])
        with self.assertRaises(ValueError):
            gates(run([0.0] * 12), [run([0.0] * 12)] * 2, [run([0.0] * 12)])
        only_g1 = gates(run([0.0] * 12), [run([1.0] * 12)] * 2)
        self.assertEqual((only_g1['G1']['passed'], only_g1['G2']), (True, None))

    def test_excluded_prompts_leave_every_mean(self):
        # Seed 1 is better than the base only on k0-k2; leaving them out flips G1.
        base = run([0.0] * 12)
        gpt = [run([1.0] * 3 + [0.0] * 9), run([1.0] * 3 + [0.0] * 9)]
        self.assertTrue(gates(base, gpt)['G1']['difference'] > 0)
        result = gates(base, gpt, excluded=['k0', 'k1', 'k2'])
        self.assertEqual((result['prompts'], result['excluded']), (9, ['k0', 'k1', 'k2']))
        self.assertEqual(result['primary']['gpt_finetuned'], [0.0, 0.0])
        self.assertEqual(result['G1']['difference'], 0.0)
        self.assertFalse(result['G1']['passed'])
        with self.assertRaises(ValueError):
            gates(base, gpt, excluded=['missing'])

    def test_load_rejects_greedy_and_subsets(self):
        with tempfile.TemporaryDirectory() as folder:

            def write(name, **fields):
                data = {
                    'profile': 'sampling',
                    'limit': None,
                    'split': 'test',
                    'split_sha256': 's',
                    'checkpoint_sha256': 'c',
                    'summary': {'primary': 0.5, 'per_prompt': {'a': 0.5}},
                }
                data.update(fields)
                path = Path(folder) / name
                path.write_text(json.dumps(data), encoding='utf-8')
                return path

            self.assertEqual(load(write('ok.json'))['per_prompt'], {'a': 0.5})
            with self.assertRaises(ValueError):
                load(write('greedy.json', profile='greedy'))
            with self.assertRaises(ValueError):
                load(write('subset.json', limit=5))


if __name__ == '__main__':
    unittest.main()

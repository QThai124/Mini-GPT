"""Scoring and comparison helpers for generated lục bát lines."""

import unittest

from scripts.analysis.luc_bat_generate import generation_configs, paired_bootstrap, score

SIX = 'Trăm năm trong cõi người ta,'
EIGHT = 'Chữ tài chữ mệnh khéo là ghét nhau.'


class LucBatGenerateTests(unittest.TestCase):
    def test_profiles_are_fixed(self):
        sampling = generation_configs('sampling', 128)
        self.assertEqual([c.seed for c in sampling], [2026, 2027, 2028])
        self.assertEqual(
            {(c.temperature, c.top_k, c.top_p, c.greedy, c.max_new_tokens) for c in sampling},
            {(0.8, 40, 1.0, False, 24)},
        )
        greedy = generation_configs('greedy', 128)
        self.assertEqual((len(greedy), greedy[0].greedy), (1, True))

    def test_score_counts_copies_against_primary(self):
        rows = [
            {'id': 'a', 'six': SIX, 'continuation': EIGHT + '\nTrải qua'},
            {'id': 'a', 'six': SIX, 'continuation': ' rồi một hôm anh ấy đi làm'},
            {'id': 'b', 'six': SIX, 'continuation': '\n' + EIGHT},
        ]
        summary = score(rows, training_lines=['Chữ tài, chữ mệnh khéo là ghét nhau'])
        self.assertEqual([r['passed'] for r in rows], [True, False, True])
        self.assertEqual([r['primary'] for r in rows], [False, False, False])
        self.assertEqual(summary['per_prompt'], {'a': 0.0, 'b': 0.0})
        fresh = score([dict(r, continuation=r['continuation']) for r in rows[:1]], training_lines=[])
        self.assertEqual((fresh['primary'], fresh['copied']), (1.0, 0.0))

    def test_paired_bootstrap(self):
        same = paired_bootstrap({'a': 0.5, 'b': 1.0}, {'a': 0.5, 'b': 1.0}, resamples=200)
        self.assertEqual((same['difference'], same['low'], same['high']), (0.0, 0.0, 0.0))
        better = paired_bootstrap({k: 1.0 for k in 'abcdef'}, {k: 0.0 for k in 'abcdef'}, resamples=200)
        self.assertGreater(better['low'], 0)
        self.assertEqual(
            paired_bootstrap({'a': 1, 'b': 0}, {'a': 0, 'b': 0}, resamples=500, seed=3),
            paired_bootstrap({'a': 1, 'b': 0}, {'a': 0, 'b': 0}, resamples=500, seed=3),
        )
        with self.assertRaises(ValueError):
            paired_bootstrap({'a': 1.0}, {'b': 1.0})


if __name__ == '__main__':
    unittest.main()

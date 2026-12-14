"""Diagnostics for generated lục bát lines."""

import unittest

from scripts.analysis.luc_bat_diagnostics import (
    chance,
    eight_tones,
    prompt_dependence,
    real_line_recall,
    shared_run_rate,
)

PAIRS = [
    ('Trăm năm trong cõi người ta,', 'Chữ tài chữ mệnh khéo là ghét nhau.'),
    ('Trải qua một cuộc bể dâu,', 'Những điều trông thấy mà đau đớn lòng.'),
]


class LucBatDiagnosticsTests(unittest.TestCase):
    def test_eight_tones(self):
        result = eight_tones([eight for _, eight in PAIRS] + ['Một hai ba', 'Chữ tài chữ mệnh khéo lá ghét nhau'])
        self.assertEqual(result['lines'], 3)
        self.assertAlmostEqual(result['pattern_ok'], 2 / 3)
        self.assertEqual(result['position_ok'][2], 1.0)
        self.assertAlmostEqual(result['position_ok'][6], 2 / 3)
        self.assertEqual(eight_tones(['Một hai ba']), {'lines': 0})

    def test_chance_is_seeded_and_bounded(self):
        first, second = chance(PAIRS, permutations=5, seed=3), chance(PAIRS, permutations=5, seed=3)
        self.assertEqual(first, second)
        self.assertTrue(0 <= first['passed'] <= first['rhyme_lenient'] <= 1)

    def test_shared_run_rate(self):
        training = ['Chữ tài chữ mệnh khéo là ghét nhau.']
        self.assertEqual(shared_run_rate(['Mệnh khéo là ghét ai', 'Một hai ba bốn năm'], training), 0.5)

    def test_prompt_dependence_counts_repeats_within_a_seed(self):
        def row(seed, line, primary=False):
            return {'sample_seed': seed, 'generated_eight': line, 'primary': primary}

        rows = [
            row(1, 'Một hai ba.', True),
            row(1, 'một hai ba'),
            row(1, 'Bốn năm'),
            row(1, 'Sáu bảy'),
            row(2, 'Một hai ba'),
            row(2, 'Tám chín', True),
            row(2, 'Mười'),
            row(2, 'Mười một'),
        ]
        result = prompt_dependence(rows)
        self.assertAlmostEqual(result['distinct_share'], (3 / 4 + 4 / 4) / 2)
        self.assertEqual((result['repeated_share'], result['primary_samples']), (2 / 8, 2))
        self.assertEqual(result['primary_from_repeated'], 0.5)
        self.assertIsNone(prompt_dependence([row(1, 'Một')])['primary_from_repeated'])

    def test_real_line_recall_ignores_case_and_punctuation(self):
        rows = [
            {
                'id': 'a',
                'generated_eight': 'Chữ tài chữ mệnh khéo là ghét nhau',
                'real_eight': 'Chữ tài chữ mệnh khéo là ghét nhau.',
            },
            {'id': 'b', 'generated_eight': 'Một dòng khác', 'real_eight': 'Những điều trông thấy mà đau đớn lòng.'},
            {
                'id': 'b',
                'generated_eight': 'NHỮNG điều trông thấy, mà đau đớn lòng',
                'real_eight': 'Những điều trông thấy mà đau đớn lòng.',
            },
        ]
        self.assertEqual(real_line_recall(rows), {'samples': 3, 'equal_to_real': 2 / 3})
        flagged = real_line_recall(rows, {'b'})
        self.assertEqual((flagged['flagged_samples'], flagged['flagged_equal_to_real']), (2, 0.5))


if __name__ == '__main__':
    unittest.main()

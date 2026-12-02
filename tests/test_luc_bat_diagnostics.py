"""Diagnostics for generated lục bát lines."""

import unittest

from scripts.luc_bat_diagnostics import chance, eight_tones, shared_run_rate

PAIRS = [('Trăm năm trong cõi người ta,', 'Chữ tài chữ mệnh khéo là ghét nhau.'),
         ('Trải qua một cuộc bể dâu,', 'Những điều trông thấy mà đau đớn lòng.')]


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


if __name__ == '__main__':
    unittest.main()

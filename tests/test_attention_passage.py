"""Passage, prompt and continuation shares use continuation queries; the bootstrap is fixed by its seed."""

import unittest

import torch

from scripts.analysis.attention_passage import bootstrap_difference, pick_cases, region_shares, summarise


class RegionShareTests(unittest.TestCase):
    def test_regions_and_lifts(self):
        # <bos>, passage (2), prompt (1), continuation (2). Queries 3 and 4 predict
        # the continuation; query 5 has nothing left to predict.
        weights = torch.zeros(1, 6, 6)
        weights[0, 3, :4] = torch.tensor([.5, .25, .25, 0.])
        weights[0, 4, :5] = torch.tensor([0., 0., .5, .25, .25])
        weights[0, 5, :6] = 1 / 6  # ignored
        for row in range(3):
            weights[0, row, :row + 1] = 1 / (row + 1)
        shares = region_shares(weights, 2, 1)
        self.assertAlmostEqual(shares['bos'], .25)
        self.assertAlmostEqual(shares['passage'], .5)
        self.assertAlmostEqual(shares['prompt'], .125)
        self.assertAlmostEqual(shares['continuation'], .125)
        self.assertAlmostEqual(shares['passage_excluding_bos'], (1 + .5) / 2)
        # Query 3 sees three non-<bos> keys, two of them passage: uniform 2/3, actual 1, lift 1.5.
        # Query 4 sees four, two passage: uniform 1/2, actual 1/2, lift 1.
        self.assertAlmostEqual(shares['passage_lift'], (1.5 + 1) / 2)
        # Prompt: query 3 gives it 0 (uniform 1/3), query 4 gives .25 (uniform 1/4): lifts 0 and 1.
        self.assertAlmostEqual(shares['prompt_lift'], .5)

    def test_needs_every_region(self):
        with self.assertRaises(ValueError):
            region_shares(torch.full((1, 4, 4), .25), 2, 1)  # no continuation query
        with self.assertRaises(ValueError):
            region_shares(torch.full((1, 5, 5), .2), 0, 1)


class SummaryTests(unittest.TestCase):
    def rows(self):
        def layer(lift):
            return {key: lift for key in ('bos', 'passage', 'prompt', 'continuation', 'passage_excluding_bos',
                                          'passage_lift', 'prompt_lift', 'entropy')}
        rows = []
        for number in range(12):
            unsupported = number % 3 != 0
            lift = (0.5 if unsupported else 1.5) + number / 100
            rows.append({'key': f'f/{number:02d}', 'file': 'f', 'id': f'{number:02d}',
                         'unsupported_detail': unsupported, 'passage_tokens': 50 + number,
                         'layers': [layer(lift), layer(1.0)]})
        return rows

    def test_bootstrap_is_seeded_and_brackets_the_difference(self):
        a, b = [1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 1.0]
        first, second = bootstrap_difference(a, b, draws=500), bootstrap_difference(a, b, draws=500)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first['difference'], 2.5 - 2 / 3)
        self.assertLessEqual(first['low'], first['difference'])
        self.assertGreaterEqual(first['high'], first['difference'])

    def test_summary_flags_only_layers_whose_interval_excludes_zero(self):
        summary = summarise(self.rows(), 2)
        self.assertEqual((summary['supported'], summary['unsupported']), (4, 8))
        self.assertEqual(summary['layers_with_interval_excluding_zero'], [1])
        self.assertLess(summary['layers'][0]['passage_lift']['unsupported_minus_supported']['high'], 0)

    def test_cases_are_the_first_ids_of_each_group(self):
        self.assertEqual(pick_cases(self.rows(), 'f'), ('f/00', 'f/01'))


if __name__ == '__main__':
    unittest.main()

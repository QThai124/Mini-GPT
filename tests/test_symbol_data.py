import unittest

from data.prepare_quality_v5 import bucket
from data.prepare_quality_v5e3 import symbol_bindings


class SymbolDataTests(unittest.TestCase):
    def test_swapped_bindings_change_answers_with_identical_questions(self):
        rows = list(symbol_bindings('train', 100))
        for i in range(0, len(rows), 5):
            forward, inverse, swapped_forward, swapped_inverse, copy = rows[i:i+5]
            for row in (forward, swapped_forward):
                self.assertEqual(row['response'], row['facts'][row['query_symbol']])
            for row in (inverse, swapped_inverse):
                self.assertEqual(row['facts'][row['response']], row['query_value'])
                self.assertEqual(row['kind'], 'copy')  # Exact hyphens/digits matter.
            for a, b in ((forward, swapped_forward), (inverse, swapped_inverse)):
                self.assertEqual(a['group'], b['group'])
                self.assertEqual(a['prompt'].split('\nCâu hỏi:')[1], b['prompt'].split('\nCâu hỏi:')[1])
                self.assertNotEqual(a['response'], b['response'])
            self.assertEqual(copy['response'], copy['prompt'].split('"')[1])

    def test_whole_symbols_are_disjoint_across_splits_and_preserve_leading_zero(self):
        pools = {}
        for split in ('train', 'val', 'test'):
            rows = list(symbol_bindings(split, 200))
            pools[split] = {code for row in rows for code in row['symbols']}
            for code in pools[split]:
                self.assertEqual(bucket('symbol:' + code), split)
                self.assertRegex(code, r'^[A-Z]{2,4}-\d{3}$')
        self.assertTrue(any(code.split('-')[1].startswith('0') for code in pools['train']))
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse(pools[a] & pools[b])


if __name__ == '__main__': unittest.main()

"""Verse boundaries and held-out lines survive preprocessing and deduplication."""

import unicodedata
import unittest

from data.prepare_luc_bat import partition, words


class LucBatDataTests(unittest.TestCase):
    def lines(self, count=40):
        # Unique alphabetic syllables keep fixtures distinct after normalization.
        result = []
        for i in range(count):
            key = 'x' + chr(97 + i // 26) + chr(97 + i % 26)
            result += [f'{key} một hai ba bốn năm', f'{key} một hai ba bốn năm sáu bảy']
        return result

    def test_contiguous_blocks_and_guard_do_not_recombine_lines(self):
        source = self.lines()
        splits, rejected, boundaries = partition(source, guard=1)
        self.assertEqual(boundaries, (32, 36))
        self.assertEqual(len(rejected), 4)
        for rows in splits.values():
            for row in rows:
                first, last = row['source_lines']
                self.assertEqual(last, first + 1)
                self.assertEqual(row['text'], '\n'.join(source[first - 1 : last]))
        self.assertLess(splits['train'][-1]['source_lines'][1], splits['val'][0]['source_lines'][0])
        self.assertLess(splits['val'][-1]['source_lines'][1], splits['test'][0]['source_lines'][0])

    def test_duplicate_verse_in_later_split_is_removed_not_moved(self):
        source = self.lines()
        source[66] = source[0].upper() + '!'
        splits, rejected, _ = partition(source, guard=0)
        self.assertTrue(
            any(r['line_start'] == 67 and r['reason'] == 'line_overlap_with_earlier_split' for r in rejected)
        )
        self.assertFalse(any(row['source_lines'][0] == 67 for rows in splits.values() for row in rows))

    def test_malformed_pair_is_rejected_without_shifting_all_later_pairs(self):
        source = self.lines()
        source[0] = 'thiếu tiếng'
        splits, rejected, _ = partition(source, guard=0)
        self.assertEqual(rejected[0]['reason'], 'not_6_8')
        self.assertEqual(splits['train'][0]['source_lines'], [3, 4])
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            partition(source[:-1])

    def test_syllable_count_preserves_vietnamese_accents(self):
        self.assertEqual(
            words(unicodedata.normalize('NFD', 'Trăm năm trong cõi người ta,')),
            ['trăm', 'năm', 'trong', 'cõi', 'người', 'ta'],
        )


if __name__ == '__main__':
    unittest.main()

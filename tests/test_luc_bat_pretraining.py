import unittest
import unicodedata

try:
    import ahocorasick
except ImportError:
    ahocorasick = None

from data.audit_luc_bat_pretraining import phrase_index, scan


@unittest.skipIf(ahocorasick is None, 'pyahocorasick required')
class PretrainingOverlapTests(unittest.TestCase):
    def setUp(self):
        self.line = 'Trăm năm trong cõi người ta'
        self.other = 'Chữ tài chữ mệnh khéo là ghét nhau'
        self.index = phrase_index({'val': [{'id': 'p1', 'text': self.line + '\n' + self.other}]})

    def test_unicode_punctuation_and_document_edge_matches(self):
        text = unicodedata.normalize('NFD', self.line.upper() + ',\n' + self.other + '.')
        hits = scan(self.index, [{'id': 'article', 'text': text}], 'train')
        self.assertEqual(len(hits), 3)
        self.assertEqual(sum(loc['kind'] == 'couplet' for h in hits for loc in h['poetry_locations']), 1)

    def test_substring_inside_syllable_is_not_a_match(self):
        self.assertEqual(scan(self.index, [{'id': 'a', 'text': self.line + 'xyz'}], 'train'), [])
        self.assertEqual(scan(self.index, [{'id': 'a', 'text': 'xyz' + self.line}], 'train'), [])

    def test_repeated_quote_is_counted_once_per_article(self):
        hits = scan(self.index, [{'id': 'a', 'text': self.line + '. ' + self.line}], 'train')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]['poetry_locations'][0]['line'], 1)


if __name__ == '__main__':
    unittest.main()

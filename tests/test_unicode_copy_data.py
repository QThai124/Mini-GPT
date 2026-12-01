import unittest
import unicodedata

from data.prepare_quality_v5 import bucket
from data.prepare_quality_v5e5 import unicode_copy_rows
from data.vi_tokenizer import load_text_tokenizer


class UnicodeCopyDataTests(unittest.TestCase):
    def test_supported_literal_codepoints_and_case_survive_tokenization(self):
        tokenizer = load_text_tokenizer('outputs/quality-v5b1/tokenizer.json')
        rows = list(unicode_copy_rows('train', 200))
        self.assertEqual({r['copy_case'] for r in rows}, {'lower', 'upper', 'mixed'})
        self.assertEqual({r['unicode_normalization'] for r in rows}, {'NFC'})
        for r in rows:
            self.assertEqual(r['response'], r['prompt'].split('"')[1])
            self.assertEqual(unicodedata.normalize('NFC', r['response']), r['response'])
            self.assertEqual(tokenizer.decode(tokenizer.encode(r['response']).ids), r['response'])
            self.assertEqual(r['group'], 'unicode-literal:' + unicodedata.normalize('NFC', r['response']).casefold())

    def test_casefolded_canonical_groups_and_templates_are_split(self):
        groups, templates = {}, {}
        for split in ('train', 'val', 'test'):
            rows = list(unicode_copy_rows(split, 200))
            groups[split] = {r['group'] for r in rows}
            templates[split] = {r['question_form'] for r in rows}
            self.assertEqual(len(groups[split]), 200)
            self.assertTrue(all(bucket(r['group']) == split for r in rows))
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse(groups[a] & groups[b])
            self.assertFalse(templates[a] & templates[b])


if __name__ == '__main__': unittest.main()

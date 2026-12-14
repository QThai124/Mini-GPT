import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from evaluate.paired_review import CRITERIA, score, export_packet, compare_reviews


class PairedReviewTests(unittest.TestCase):
    def test_all_scores_and_unfilled_values(self):
        for values in itertools.product(range(3), repeat=3):
            result = score(dict(zip(CRITERIA, values)))
            self.assertEqual(result['passed'], sum(values) >= 5 and min(values) > 0)
        self.assertIsNone(score(dict.fromkeys(CRITERIA))['passed'])
        for value in (True, -1, 3, 1.5, '2'):
            values = dict.fromkeys(CRITERIA)
            values['relevance'] = value
            with self.assertRaises(ValueError):
                score(values)

    def fixtures(self):
        left = [
            {
                'id': f'id{i}',
                'prompt': f'Prompt {i} ',
                'continuation': '</script><b>TEMPLATE</b>',
                'config': {'seed': 42},
            }
            for i in range(56)
        ]
        right = copy.deepcopy(left)
        for row in right:
            row['continuation'] = 'Another output'
        return left, right

    def test_export_has_all_outputs_and_only_blank_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'review'
            left, right = self.fixtures()
            result = export_packet(left, right, out)
            self.assertEqual(result['outputs'], 112)
            for slot in ('A', 'B'):
                blank = json.loads((out / f'review-{slot}-blank.json').read_text())
                self.assertEqual(len(blank['rows']), 112)
                self.assertTrue(all(all(v is None for v in r['scores'].values()) for r in blank['rows']))
                page = (out / f'review-{slot}.html').read_text(encoding='utf8')
                self.assertIn('&lt;/script&gt;&lt;b&gt;TEMPLATE&lt;/b&gt;', page)
                self.assertNotIn('"arm":', page)
            with self.assertRaises(ValueError):
                export_packet(left, right, out)

    def test_changed_prompt_or_sampling_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key, value in [('prompt', 'changed'), ('config', {'seed': 43})]:
                left, right = self.fixtures()
                right[0][key] = value
                with self.assertRaisesRegex(ValueError, 'prompts or generation'):
                    export_packet(left, right, Path(tmp) / key)

    def test_decoding_variant_allows_only_repetition_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = self.fixtures()
            for row in right:
                row['config'] = {'seed': 42, 'repetition_scope': 'generated'}
            with self.assertRaisesRegex(ValueError, 'prompts or generation'):
                export_packet(left, right, Path(tmp) / 'model-pair', purpose='quality_run')
            result = export_packet(left, right, Path(tmp) / 'variant', purpose='decoding_variant')
            self.assertEqual(result['outputs'], 112)
            page = (Path(tmp) / 'variant' / 'review-A.html').read_text(encoding='utf8')
            self.assertIn('hai cách giải mã', page)
            self.assertNotIn('generated', page)
            cases = [
                ({'seed': 43, 'repetition_scope': 'generated'}, 'other key'),
                ({'seed': 42, 'repetition_scope': 'sequence'}, 'same scope'),
                ({'seed': 42}, 'missing scope'),
            ]
            for config, name in cases:
                left, right = self.fixtures()
                for row in right:
                    row['config'] = config
                with self.subTest(name), self.assertRaisesRegex(ValueError, 'prompts or generation'):
                    export_packet(left, right, Path(tmp) / name, purpose='decoding_variant')
            with self.assertRaisesRegex(ValueError, 'purpose'):
                export_packet(*self.fixtures(), Path(tmp) / 'bad', purpose='other')

    def test_incomplete_labels_rejected_and_disagreement_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'review'
            export_packet(*self.fixtures(), out)
            a = json.loads((out / 'review-A-blank.json').read_text())
            a['reviewer'] = 'Reviewer A'
            b = json.loads((out / 'review-B-blank.json').read_text())
            b['reviewer'] = 'Reviewer B'

            def compare(x=a, y=b):
                return compare_reviews(out / 'packet.json', out / 'mapping-private.json', x, y)

            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                compare()
            for review in (a, b):
                for r in review['rows']:
                    r['scores'] = dict.fromkeys(CRITERIA, 2)
            b['rows'][0]['scores']['coherence'] = 0
            with self.assertRaisesRegex(ValueError, 'explanation'):
                compare()
            b['rows'][0]['note'] = 'Synthetic disagreement used only to verify the collector.'
            result = compare()
            self.assertEqual(len(result['disagreements']), 1)
            self.assertEqual(result['disagreements'][0]['A']['scores']['coherence'], 2)
            self.assertEqual(result['disagreements'][0]['B']['scores']['coherence'], 0)
            self.assertFalse(result['adjudicated'])
            bad = copy.deepcopy(b)
            bad['rows'][1] = bad['rows'][0]
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                compare(a, bad)
            bad = copy.deepcopy(b)
            bad['packet_sha256'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'packet'):
                compare(a, bad)
            bad = copy.deepcopy(b)
            bad['reviewer'] = a['reviewer']
            with self.assertRaisesRegex(ValueError, 'independent'):
                compare(a, bad)


if __name__ == '__main__':
    unittest.main()

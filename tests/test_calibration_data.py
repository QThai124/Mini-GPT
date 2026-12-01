import unittest

from data.prepare_quality_v5 import bucket, MISSING
from data.prepare_quality_v5d import UNKNOWN
from data.prepare_quality_v5e4 import calibration_rows


class CalibrationDataTests(unittest.TestCase):
    def test_identical_questions_change_answer_only_with_evidence(self):
        rows = list(calibration_rows('train', 50))
        for i in range(0, len(rows), 4):
            group = rows[i:i+4]
            self.assertEqual(len({r['prompt'].split('Câu hỏi: ')[1] for r in group}), 1)
            self.assertEqual(len({r['group'] for r in group}), 1)
            self.assertEqual(group[0]['response'], UNKNOWN)
            self.assertNotIn('Đoạn văn:', group[0]['prompt'])
            self.assertEqual(sum(r['kind'] == 'missing' for r in group), 1)
            for r in group[1:]:
                self.assertEqual(len(r['facts']), 2)
                if r['kind'] == 'missing':
                    self.assertNotIn(r['attribute'], r['facts'])
                    self.assertEqual(r['response'], MISSING)
                else:
                    self.assertEqual(r['response'], r['facts'][r['attribute']])
                    self.assertIn(r['response'], r['prompt'].split('\nCâu hỏi:')[0])

    def test_context_format_does_not_reveal_answerability(self):
        rows = list(calibration_rows('train', 30))
        for i in range(0, len(rows), 12):
            groups = {}
            for r in rows[i:i+12]:
                if r['evidence'] == 'absent': continue
                context = r['prompt'].split('\nCâu hỏi:')[0]
                groups.setdefault(context, []).append(r)
            self.assertEqual(len(groups), 3)
            for cases in groups.values():
                self.assertEqual(sorted(r['kind'] for r in cases), ['missing', 'reading', 'reading'])

    def test_names_and_question_forms_are_split_without_prompt_conflicts(self):
        pools, forms = {}, {}
        for split in ('train', 'val', 'test'):
            rows = list(calibration_rows(split, 100))
            pools[split] = {r['entity'] for r in rows}
            forms[split] = {r['question_form'] for r in rows}
            prompts = {}
            for r in rows:
                self.assertEqual(bucket(r['group']), split)
                self.assertEqual(prompts.setdefault(r['prompt'], r['response']), r['response'])
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse(pools[a] & pools[b])
            self.assertFalse(forms[a] & forms[b])


if __name__ == '__main__': unittest.main()

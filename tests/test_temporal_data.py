from collections import defaultdict
import unittest

from data.prepare_quality_v5 import MISSING
from data.prepare_quality_v5e9 import revision_rows, chain_rows, typed_missing_rows


class TemporalDataTests(unittest.TestCase):
    def test_revised_values_swap_but_questions_keep_old_current_meaning(self):
        groups = defaultdict(list)
        for row in revision_rows('train', 80): groups[row['group']].append(row)
        self.assertEqual({r['domain'] for rows in groups.values() for r in rows}, {'time', 'price'})
        self.assertEqual({r['context_form'] for rows in groups.values() for r in rows}, set(range(4)))
        for rows in groups.values():
            self.assertEqual(len(rows), 4)
            for row in rows:
                facts = row['facts']
                self.assertEqual(len({facts['old'], facts['current'], facts['distractor']}), 3)
                self.assertEqual(row['response'], facts[row['mode']])
                context = row['prompt'].split('\nCâu hỏi:')[0]
                self.assertIn(facts['old'], context); self.assertIn(facts['current'], context)
                self.assertIn(facts['target'], context.lower())
            self.assertEqual(rows[0]['response'], rows[3]['response'])
            self.assertEqual(rows[1]['response'], rows[2]['response'])
            for a, b in zip(rows[:2], rows[2:]):
                self.assertEqual(a['prompt'].split('\nCâu hỏi:')[1], b['prompt'].split('\nCâu hỏi:')[1])
                self.assertNotEqual(a['response'], b['response'])

    def test_transfer_endpoints_reverse_without_changing_middle_or_observer(self):
        groups = defaultdict(list)
        for row in chain_rows('train', 60): groups[row['group']].append(row)
        for rows in groups.values():
            self.assertEqual(len(rows), 6)
            for row in rows:
                facts = row['facts']
                self.assertEqual(len({facts[k] for k in ('initial', 'middle', 'current', 'observer')}), 4)
                self.assertEqual(row['response'], facts[row['mode']])
                self.assertIn(row['response'], row['prompt'].split('\nCâu hỏi:')[0])
            self.assertEqual(rows[0]['response'], rows[5]['response'])
            self.assertEqual(rows[2]['response'], rows[3]['response'])
            self.assertEqual(rows[1]['response'], rows[4]['response'])
            self.assertEqual(rows[0]['facts']['observer'], rows[3]['facts']['observer'])

    def test_absent_driver_cannot_be_answered_with_ticket_clerk_or_city(self):
        groups = defaultdict(list)
        for row in typed_missing_rows('train', 60): groups[row['group']].append(row)
        for rows in groups.values():
            self.assertEqual(len(rows), 4)
            present, origin, missing, origin_again = rows
            self.assertEqual(present['mode'], 'driver'); self.assertTrue(present['driver_present'])
            self.assertEqual(present['kind'], 'reading'); self.assertEqual(missing['kind'], 'missing')
            self.assertEqual(missing['response'], MISSING); self.assertIsNone(missing['facts']['driver'])
            self.assertNotEqual(present['response'], present['facts']['clerk'])
            present_context = present['prompt'].split('\nCâu hỏi:')[0]
            missing_context = missing['prompt'].split('\nCâu hỏi:')[0].removeprefix('Đoạn văn: ')
            self.assertIn(missing_context, present_context)
            self.assertLess(len(missing_context), len(present_context.removeprefix('Đoạn văn: ')))
            self.assertIn(present['facts']['clerk'], missing['prompt'])
            self.assertEqual(present['prompt'].split('\nCâu hỏi:')[1], missing['prompt'].split('\nCâu hỏi:')[1])
            self.assertEqual(origin['response'], origin_again['response'])

    def test_groups_prompts_and_heldout_question_wording_stay_separate(self):
        for generator in (revision_rows, chain_rows, typed_missing_rows):
            generated = {split:list(generator(split, 50)) for split in ('train', 'val', 'test')}
            self.assertEqual(generated['val'], list(generator('val', 50)))
            for split, rows in generated.items():
                expected = set(range(4)) if split == 'train' else {4 if split == 'val' else 5}
                self.assertEqual({r['question_form'] for r in rows}, expected)
            for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
                self.assertFalse({r['group'] for r in generated[a]} & {r['group'] for r in generated[b]})
                self.assertFalse({r['prompt'] for r in generated[a]} & {r['prompt'] for r in generated[b]})


if __name__ == '__main__': unittest.main()

from collections import defaultdict
import unittest

from data.prepare_quality_v5 import MISSING
from data.prepare_quality_v5e2 import rule_contrasts, role_contrasts, schedule_contrasts


class ContrastDataTests(unittest.TestCase):
    def test_policy_pairs_change_only_polarity_and_keep_full_summary(self):
        rows = list(rule_contrasts('train', 40))
        for i in range(0, len(rows), 6):
            yes, yes_summary, yes_missing, no, no_summary, no_missing = rows[i:i+6]
            self.assertEqual(yes['group'], no['group'])
            self.assertEqual(yes['prompt'].split('\nCâu hỏi:')[1], no['prompt'].split('\nCâu hỏi:')[1])
            self.assertEqual(yes['prompt'], no['prompt'].replace('không được phép', 'được phép'))
            self.assertTrue(yes['response'].startswith('Có.'))
            self.assertTrue(no['response'].startswith('Không.'))
            self.assertEqual(yes_summary['response'], no_summary['response'].replace('không được phép', 'được phép'))
            for row in (yes_summary, no_summary):
                f = row['facts']
                for text in (str(f['start'])+' giờ', str(f['end'])+' giờ', f['day'], f['action']):
                    self.assertIn(text, row['response'])
            self.assertEqual(yes_missing['response'], MISSING)
            self.assertEqual(no_missing['response'], MISSING)
            self.assertNotIn('vé', yes_missing['prompt'].split('\nCâu hỏi:')[0])

    def test_role_reversal_preserves_group_and_swaps_correct_people(self):
        rows = list(role_contrasts('train', 60))
        for i in range(0, len(rows), 4):
            giver, receiver, reverse_giver, reverse_receiver = rows[i:i+4]
            self.assertEqual(giver['group'], reverse_receiver['group'])
            self.assertEqual(giver['response'], reverse_receiver['response'])
            self.assertEqual(receiver['response'], reverse_giver['response'])
            self.assertNotEqual(giver['response'], receiver['response'])
            for row in rows[i:i+4]:
                self.assertEqual(row['response'], row['facts'][row['mode']])
                self.assertNotEqual(row['response'], row['facts']['observer'])
                self.assertIn(row['response'], row['prompt'].split('\nCâu hỏi:')[0])

    def test_schedule_answers_distinguish_original_from_new_day(self):
        for row in schedule_contrasts('train', 60):
            facts = row['facts']
            self.assertNotEqual(facts['old'], facts['new'])
            if row['mode'] == 'summary':
                self.assertIn(facts['new'], row['response'])
                self.assertIn(facts['reason'], row['response'])
                self.assertNotIn(facts['old'], row['response'])
            else:
                self.assertEqual(row['response'], facts[row['mode']])

    def test_both_polarities_and_roles_stay_in_one_split(self):
        groups = {}
        for split in ('train', 'val', 'test'):
            rows = [*rule_contrasts(split, 80), *schedule_contrasts(split, 80), *role_contrasts(split, 80)]
            groups[split] = {r['group'] for r in rows}
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse(groups[a] & groups[b])


if __name__ == '__main__': unittest.main()

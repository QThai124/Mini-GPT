from collections import defaultdict
import unittest

from data.prepare_quality_v5e8 import policy_composition,transfer_composition


class CompositionDataTests(unittest.TestCase):
    def test_permission_and_violation_are_logical_complements_for_each_location(self):
        rows=list(policy_composition('train',50));groups=defaultdict(list)
        for row in rows:groups[row['group']].append(row)
        self.assertEqual(len(groups),50)
        for group in groups.values():
            self.assertEqual(len(group),12)
            for row in group:
                facts=row['facts'];self.assertNotEqual(facts['permitted'],facts['forbidden'])
                if row['mode'] in ('allowed','violation'):
                    expected=row['queried_place']==facts['permitted']
                    if row['mode']=='violation':expected=not expected
                    self.assertEqual(row['response'],'Có.' if expected else 'Không.')
                else:self.assertEqual(row['response'],facts[row['mode']])
            for mode in ('allowed','violation','permitted','forbidden'):
                left=[r for r in group if not r['reverse'] and r['mode']==mode]
                right=[r for r in group if r['reverse'] and r['mode']==mode]
                for a,b in zip(left,right):
                    self.assertEqual(a['prompt'].split('\nCâu hỏi:')[1],b['prompt'].split('\nCâu hỏi:')[1])
                    self.assertNotEqual(a['response'],b['response'])

    def test_transfers_reverse_giver_receiver_not_observer_and_keep_object_evidence(self):
        groups=defaultdict(list)
        for row in transfer_composition('train',70):groups[row['group']].append(row)
        styles=set()
        for rows in groups.values():
            self.assertEqual(len(rows),6)
            for row in rows:
                styles.add(row['context_form']);facts=row['facts']
                self.assertEqual(len({facts[k] for k in ('giver','recipient','observer')}),3)
                self.assertEqual(row['response'],facts[row['mode']])
                self.assertIn(row['response'],row['prompt'].split('\nCâu hỏi:')[0])
                self.assertNotEqual(facts['object'],facts['other_object'])
            self.assertEqual(rows[0]['response'],rows[4]['response'])
            self.assertEqual(rows[1]['response'],rows[3]['response'])
            self.assertEqual(rows[2]['response'],rows[5]['response'])
        self.assertEqual(styles,set(range(8)))

    def test_split_groups_prompts_and_question_forms_do_not_overlap(self):
        groups={};prompts={}
        for split in ('train','val','test'):
            rows=[*policy_composition(split,80),*transfer_composition(split,80)]
            groups[split]={r['group'] for r in rows};prompts[split]={r['prompt'] for r in rows}
            allowed=set(range(4)) if split=='train' else {4} if split=='val' else {5}
            self.assertEqual({r['question_form'] for r in rows},allowed)
        for left,right in (('train','val'),('train','test'),('val','test')):
            self.assertFalse(groups[left]&groups[right]);self.assertFalse(prompts[left]&prompts[right])

    def test_generation_is_reproducible(self):
        for generator in (policy_composition,transfer_composition):
            self.assertEqual(list(generator('val',20)),list(generator('val',20)))


if __name__=='__main__':unittest.main()

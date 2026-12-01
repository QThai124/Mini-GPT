import unittest

from data.prepare_quality_v5 import MISSING
from data.prepare_quality_v5e import GIVEN, evidence_rows, remove_conflicting_training_prompts


class EntityDataTests(unittest.TestCase):
    def test_answers_bind_to_actual_entity_and_inverse_has_unique_value(self):
        for row in evidence_rows('train', 200):
            if row['kind'] == 'copy':
                self.assertEqual(row['response'], row['prompt'].split('"')[1])
                continue
            q, facts = row['query'], row['facts']
            if row['kind'] == 'missing':
                self.assertTrue(q['entity'] not in facts or q['attribute'] != row['attribute'])
                self.assertEqual(row['response'], MISSING)
            elif q['inverse']:
                self.assertEqual(row['response'], q['entity'])
                self.assertEqual(list(facts.values()).count(facts[q['entity']]), 1)
            else:
                self.assertEqual(row['response'], facts[q['entity']])

    def test_entities_and_groups_are_disjoint_and_context_does_not_reveal_answerability(self):
        pools = {s: set(GIVEN[s]) for s in GIVEN}
        groups = {}
        for split in GIVEN:
            rows = list(evidence_rows(split, 100))
            groups[split] = {r['group'] for r in rows}
            for i in range(0, len(rows), 4):
                direct, inverse, missing, copy = rows[i:i+4]
                self.assertEqual(direct['prompt'].split('\nCâu hỏi:')[0], missing['prompt'].split('\nCâu hỏi:')[0])
                self.assertEqual(direct['prompt'].split('\nCâu hỏi:')[0], inverse['prompt'].split('\nCâu hỏi:')[0])
                self.assertEqual(direct['group'], copy['group'])
                for name in direct['facts']:
                    self.assertIn(name.split()[-1], pools[split])
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse(pools[a] & pools[b])
            self.assertFalse(groups[a] & groups[b])

    def test_quarantine_keeps_valid_punctuation_variants_but_preserves_sign_and_copy_case(self):
        rows = []
        for prompt, kind, answers in [('ambiguous', 'real_reading', ['Qwest', 'Level 3']),
                                       ('punctuation', 'translated_reading', ['Christoph Waltz', 'Christoph Waltz.']),
                                       ('sign', 'arithmetic', ['5', '-5']),
                                       ('case', 'copy', ['Mai', 'mai'])]:
            for answer in answers:
                rows.append(dict(prompt=prompt, kind=kind, response=answer, id=str(len(rows))))
        clean, rejected = remove_conflicting_training_prompts(rows)
        self.assertEqual([r['prompt'] for r in clean], ['punctuation', 'punctuation'])
        self.assertEqual(set(rejected), {'ambiguous', 'sign', 'case'})
        self.assertEqual(len(rows), 8)


if __name__ == '__main__':
    unittest.main()

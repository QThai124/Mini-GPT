"""Check labels against generated evidence rather than assuming template correctness."""
import unittest
import re
from data.prepare_quality_v5 import MISSING
from data.prepare_quality_v5c import fact_reading, word_problems
from data.prepare_quality_v5d import narratives, text_operations, fictional_names, summaries, word_variants, relation_reading, basic_fact_replay, UNKNOWN


class QualityDataTests(unittest.TestCase):
    def test_narratives_have_answer_in_passage_and_missing_attributes_absent(self):
        for row in narratives('train',100):
            passage=row['prompt'].split('\nCâu hỏi:')[0]
            if row['kind']=='reading':
                self.assertIn(row['response'].lower(),passage.lower())
                if row['schema']=='prices':
                    self.assertRegex(row['response'],r'^\d+\.000 đồng$')
            else:
                self.assertEqual(row['response'],MISSING)
                absent_word={'actions':'tuổi','travel':'vé','prices':'sản xuất','rank':'điểm'}[row['schema']]
                self.assertNotIn(absent_word,passage.lower())

    def test_copy_preserves_exact_case_and_digits(self):
        rows=list(text_operations('train',100))
        for row in rows:
            quoted=re.search(r'"([^"]+)"',row['prompt']).group(1)
            self.assertEqual(row['response'],quoted)
        self.assertTrue(any(r['response'].isupper() for r in rows))
        self.assertTrue(any('.000' in r['response'] for r in rows))

    def test_fictional_name_abstention_is_paired_with_grounded_answer(self):
        rows=list(fictional_names('train',30))
        for absent,present in zip(rows[::2],rows[1::2]):
            self.assertEqual(absent['group'],present['group'])
            self.assertEqual(absent['response'],UNKNOWN)
            self.assertNotIn('Đoạn văn:',absent['prompt'])
            self.assertEqual(absent['prompt'],present['prompt'].split('\n',1)[1])
            self.assertIn(present['response'],present['prompt'].split('\n',1)[0])

    def test_summary_keeps_all_facts_and_number_word_answers_stay_correct(self):
        for row in summaries('train',100):
            facts=row['facts']
            for value in (facts['place'].capitalize(),str(facts['start'])+' giờ',str(facts['end'])+' giờ',facts['rule'],facts['day']):
                self.assertIn(value,row['response'])
                self.assertIn(value,row['prompt'])
        for row in word_variants('train',word_problems('train',100)):
            a,b=row['operands'];op=row['operation']
            self.assertEqual(int(row['response']),a+b if op=='cộng' else a-b if op=='trừ' else a*b)

    def test_narrative_copy_summary_and_names_are_split_by_case(self):
        groups={s:{r['group'] for r in [*narratives(s,100),*text_operations(s,100),*summaries(s,100),*fictional_names(s,100),*relation_reading(s,100)]} for s in ('train','val','test')}
        for a,b in [('train','val'),('train','test'),('val','test')]:
            self.assertFalse(groups[a]&groups[b])

    def test_relations_preserve_correct_subject_and_value(self):
        for row in relation_reading('train',100):
            context,question=row['prompt'].split('\nCâu hỏi:')
            self.assertIn(row['response'],context)
            matching=[]
            for fact in row['facts']:
                if fact['relation']=='capital':
                    if question.startswith(f' {fact["subject"]} là thủ đô'):matching.append(fact['value'])
                    if question.startswith(f' Thủ đô của {fact["value"]} '):matching.append(fact['subject'])
                else:
                    if question.startswith(f' {fact["subject"]} đứng thứ'):matching.append('thứ '+fact['value'])
                    if question.startswith(f' Hành tinh thứ {fact["value"]} '):matching.append(fact['subject'])
            self.assertEqual(matching,[row['response']])

    def test_basic_fact_replay_distinguishes_true_and_false_and_two_sentences(self):
        rows=list(basic_fact_replay('val'))
        true=[r for r in rows if r.get('mode')=='true']
        false=[r for r in rows if r.get('mode')=='false']
        self.assertEqual(len(true),16)
        self.assertEqual(len(false),16)
        for row in true+false:
            self.assertTrue(row['response'].startswith('Đúng.' if row['mode']=='true' else 'Không.'))
            self.assertIn(row['subject'],row['response'])
            self.assertIn(row['value'],row['response'])
        for row in rows:
            if row.get('mode')=='two_sentences':self.assertEqual(row['response'].count('.'),2)

    def test_answer_and_abstention_follow_actual_available_attributes(self):
        rows=list(fact_reading('train',100))
        absent_attribute_count=0;inverse_count=0
        for row in rows:
            q=row['query'];facts=row['facts'];value=facts.get(q['entity'],{}).get(q['attribute'])
            if row['kind']=='missing':
                self.assertIsNone(value)
                self.assertEqual(row['response'],MISSING)
                absent_attribute_count+=q['entity'] in facts
            elif q['inverse']:
                self.assertEqual(row['response'],q['entity'])
                self.assertEqual(sum(v.get(q['attribute'])==value for v in facts.values()),1)
                inverse_count+=1
            else:
                self.assertEqual(row['response'],value)
        self.assertGreater(absent_attribute_count,10)
        self.assertGreater(inverse_count,0)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(a['group'],b['group'])
            self.assertEqual(a['prompt'].split('\nCâu hỏi:')[0],b['prompt'].split('\nCâu hỏi:')[0])

    def test_new_fact_and_arithmetic_groups_do_not_cross_splits(self):
        groups={s:{r['group'] for r in [*fact_reading(s,30),*word_problems(s,30)]} for s in ('train','val','test')}
        self.assertFalse(groups['train']&groups['val'])
        self.assertFalse(groups['train']&groups['test'])
        self.assertFalse(groups['val']&groups['test'])
        for row in word_problems('train',100):
            a,b=row['operands'];op=row['operation']
            self.assertEqual(int(row['response']),a+b if op=='cộng' else a-b if op=='trừ' else a*b)


if __name__=='__main__':unittest.main()

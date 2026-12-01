import unittest

from data.qa_quality import quarantine_empty_qa_answers


class QAQualityTests(unittest.TestCase):
    def test_bad_translated_spans_are_retained_in_quarantine_without_harming_copy_or_numbers(self):
        rows = [dict(id=str(i), kind=kind, response=answer) for i, (kind, answer) in enumerate([
            ('translated_reading', ' ,'), ('translated_reading', ' ).'),
            ('real_reading', ' '), ('translated_reading', ' -5'),
            ('real_reading', ' 0'), ('translated_reading', ' Ý'),
            ('translated_reading', ' A'), ('copy', ' ,'), ('format', ' []'),
        ])]
        before = [dict(r) for r in rows]
        accepted, rejected = quarantine_empty_qa_answers(rows)
        self.assertEqual([r['id'] for r in accepted], ['3', '4', '5', '6', '7', '8'])
        self.assertEqual([r['original'] for r in rejected], before[:3])
        self.assertEqual(rows, before)
        self.assertEqual(accepted[0]['response'], ' -5')


if __name__ == '__main__': unittest.main()

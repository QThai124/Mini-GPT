from copy import deepcopy
import unittest

from data.prepare_quality_v5e2 import rule_contrasts, role_contrasts
from data.prepare_quality_v5e3 import symbol_bindings
from scripts.review_contrast_results import review


class ContrastReviewTests(unittest.TestCase):
    def test_symbol_copy_keeps_case_hyphen_and_digit_exactness(self):
        rows = [dict(r, id=str(i), prediction=r['response']) for i, r in enumerate(symbol_bindings('val', 1))]
        self.assertEqual(review(rows)['project_counterfactual_symbol_binding/inverse']['both_exact'], 1)
        for changed in (rows[1]['response'].lower(), rows[1]['response'].replace('-', ''), rows[1]['response']+'0'):
            wrong = deepcopy(rows)
            wrong[1]['prediction'] = changed
            self.assertEqual(review(wrong)['project_counterfactual_symbol_binding/inverse']['both_exact'], 0)

    def test_identical_response_to_opposite_evidence_is_not_counted_as_pair_success(self):
        rows = [dict(r, id=str(i), prediction=r['response']) for i, r in enumerate(rule_contrasts('val', 2))]
        before = review(rows)
        self.assertTrue(all(x['both_exact_rate'] == 1 for x in before.values()))
        # First policy pair: output the positive answer for the prohibited case.
        rows[3]['prediction'] = rows[0]['prediction']
        after = review(rows)['project_counterfactual_policy/policy']
        self.assertEqual(after['pairs'], 2)
        self.assertEqual(after['both_exact'], 1)
        self.assertEqual(after['same_prediction_on_opposite_facts'], 1)
        self.assertEqual(after['failures'][0]['ids'], ['0', '3'])

    def test_missing_half_of_pair_is_rejected_and_role_reversal_is_validated(self):
        rows = [dict(r, id=str(i), prediction=r['response']) for i, r in enumerate(role_contrasts('val', 1))]
        self.assertTrue(all(x['both_exact_rate'] == 1 for x in review(rows).values()))
        with self.assertRaisesRegex(ValueError, 'exactly two'): review(rows[:-1])
        broken = deepcopy(rows)
        broken[2]['facts']['giver'] = 'incorrect'
        with self.assertRaisesRegex(ValueError, 'Roles must reverse'): review(broken)


if __name__ == '__main__': unittest.main()

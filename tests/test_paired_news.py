"""Fail closed on source, exclusion and arm-contamination errors."""
from copy import deepcopy
import unittest

from data.build_paired_news import validate_plan
from data.prepare_paired_news import HANDOFF_SHA256


class PairedNewsAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id="vnexpress-1", article_id="1", text_sha256="body1",
                          inherited_review=dict(source_errors=[], full_body_read=True), severity_resolution=None),
                     dict(id="vnexpress-2", article_id="2", text_sha256="body2",
                          inherited_review=dict(source_errors=[], full_body_read=True), severity_resolution=None)]
        yes, no = dict(decision="accept", reason="reviewed"), dict(decision="reject", reason="other genre")
        self.plan = dict(archive_sha256=HANDOFF_SHA256,
                         articles={"1": dict(narrative=yes, control=no),
                                   "2": dict(narrative=no, control=yes)})
        self.audit = dict(cohort_text_sha256={r["id"]: r["text_sha256"] for r in self.rows},
                          conflicting_ids=[], mandatory_hold_ids=[], cohort_shared_phrase_pairs=[])

    def test_body_changed_after_audit_is_rejected(self):
        self.rows[0]["text_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "different source bodies"):
            validate_plan(self.rows, self.plan, self.audit)

    def test_conflict_and_unresolved_protected_family_cannot_be_accepted(self):
        for field in ("conflicting_ids", "mandatory_hold_ids"):
            audit = deepcopy(self.audit)
            audit[field] = ["vnexpress-1"]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "reference conflict"):
                validate_plan(self.rows, self.plan, audit)

    def test_source_error_flag_cannot_silently_enter_clean_pool(self):
        self.rows[0]["inherited_review"]["source_errors"] = [dict(reason="name mismatch")]
        with self.assertRaisesRegex(ValueError, "flagged body"):
            validate_plan(self.rows, self.plan, self.audit)

    def test_source_article_cannot_enter_both_arms(self):
        self.plan["articles"]["1"]["control"] = dict(decision="accept", reason="mistake")
        with self.assertRaisesRegex(ValueError, "shared between arms"):
            validate_plan(self.rows, self.plan, self.audit)

    def test_related_source_phrase_across_arms_requires_review(self):
        self.audit["cohort_shared_phrase_pairs"] = [["vnexpress-1", "vnexpress-2"]]
        with self.assertRaisesRegex(ValueError, "share a source phrase"):
            validate_plan(self.rows, self.plan, self.audit)

    def test_missing_decision_cannot_shrink_the_cohort(self):
        del self.plan["articles"]["2"]
        with self.assertRaisesRegex(ValueError, "exact recovered cohort"):
            validate_plan(self.rows, self.plan, self.audit)

    def test_extraction_without_reading_is_not_admission(self):
        self.rows[0]["inherited_review"]["full_body_read"] = False
        with self.assertRaisesRegex(ValueError, "lacks a full-body reading"):
            validate_plan(self.rows, self.plan, self.audit)


if __name__ == "__main__":
    unittest.main()

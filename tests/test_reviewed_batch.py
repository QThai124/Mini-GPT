import unittest

try:
    from data.audit_reviewed_batch import phrase_index
except ModuleNotFoundError as exc:
    if exc.name != "ahocorasick":
        raise
    phrase_index = None
from data.build_reviewed_batch import check_decisions
from data.prepare_reviewed_batch import extract_body


class ReviewedBatchTests(unittest.TestCase):
    def test_source_dialogue_and_poem_lines_are_preserved(self):
        raw = ('# Truyện\n\n##\n\n"Con về nhé!"\nMột dòng thơ\nDòng thơ kế tiếp\n\n'
               '##\n\nNgười mẹ đợi con.\n\n##\n\n* Text: Tác giả\n* Translation: Người dịch\n'
               '* Language: vi\n* License: [CC-BY]\n').encode()
        title, body, meta = extract_body(raw)
        self.assertEqual(title, "Truyện")
        self.assertEqual(body, '"Con về nhé!"\nMột dòng thơ\nDòng thơ kế tiếp\n\nNgười mẹ đợi con.')
        self.assertEqual(meta["Text"], "Tác giả")

    def test_unapproved_source_rights_fail_before_acceptance(self):
        raw = b'# Test\n##\nBody\n##\n* Text: Author\n* Translation: Translator\n* Language: vi\n* License: [CC-BY-NC]'
        with self.assertRaisesRegex(ValueError, "rights"):
            extract_body(raw)

    def test_every_candidate_needs_one_decision(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            check_decisions([dict(id="one")], dict(decisions=[]), dict(matches={}, public_prompt_conflicts={}))

    def test_public_reference_conflict_prevents_acceptance(self):
        decision = dict(id="one", decision="accept", family_id="family", reason="Coherent")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            check_decisions([dict(id="one")], dict(decisions=[decision]),
                            dict(matches={}, public_prompt_conflicts={"one": ["protected-hash"]}))

    def test_two_versions_of_one_family_cannot_both_be_counted(self):
        decisions = [dict(id=sid, decision="accept", family_id="same-family", reason="Coherent")
                     for sid in ("one", "two")]
        with self.assertRaisesRegex(ValueError, "family"):
            check_decisions([dict(id="one"), dict(id="two")], dict(decisions=decisions),
                            dict(matches={}, public_prompt_conflicts={}))

    @unittest.skipIf(phrase_index is None, "Install pyahocorasick with python -m pip install -r requirements-data.txt")
    def test_short_documents_can_use_exact_matching(self):
        matcher, exact = phrase_index([dict(id="short", text="Một câu ngắn.")])
        self.assertIsNone(matcher)
        self.assertEqual(len(exact), 1)

    @unittest.skipIf(phrase_index is None, "Install pyahocorasick with python -m pip install -r requirements-data.txt")
    def test_shared_phrase_is_found_after_offset_change(self):
        body = " ".join(f"từ{i}" for i in range(30))
        matcher, _ = phrase_index([dict(id="long", text=body)])
        hits = list(matcher.iter(" trước đó " + body + " sau đó "))
        self.assertTrue(hits)
        self.assertIn("long", hits[0][1][0])

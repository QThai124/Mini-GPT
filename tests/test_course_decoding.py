from pathlib import Path
from dataclasses import asdict
import shutil
import tempfile
import unittest
from scripts.analysis.verify_course_decoding import verify, generation_config_matches
from evaluate.generation import GenerationConfig

STUDY = Path(__file__).resolve().parents[1] / 'outputs/course-decoding-v4'


class DecodingEvidenceTests(unittest.TestCase):
    def test_legacy_config_only_defaults_disabled_healing(self):
        expected = asdict(GenerationConfig())
        legacy = {k: v for k, v in expected.items() if k != 'heal_trailing_space'}
        self.assertTrue(generation_config_matches(legacy, expected))
        self.assertNotIn('heal_trailing_space', legacy)
        self.assertTrue(generation_config_matches(expected, expected))
        for value in (True, 0, None, 'false'):
            with self.subTest(value=value):
                self.assertFalse(generation_config_matches(dict(legacy, heal_trailing_space=value), expected))
        missing = dict(legacy)
        missing.pop('temperature')
        self.assertFalse(generation_config_matches(missing, expected))
        self.assertFalse(generation_config_matches(dict(legacy, temperature=1.5), expected))
        self.assertFalse(generation_config_matches(dict(legacy, unknown_option=False), expected))

    def test_legacy_config_defaults_whole_sequence_repetition_scope(self):
        expected = asdict(GenerationConfig())
        legacy = {k: v for k, v in expected.items() if k not in ('heal_trailing_space', 'repetition_scope')}
        self.assertTrue(generation_config_matches(legacy, expected))
        self.assertFalse(generation_config_matches(dict(legacy, repetition_scope='generated'), expected))
        self.assertFalse(generation_config_matches(legacy, asdict(GenerationConfig(repetition_scope='generated'))))
        self.assertFalse(generation_config_matches(dict(legacy, repetition_scope=None), expected))

    def test_complete_fixed_study_verifies(self):
        self.assertEqual(verify(STUDY)['cases'], 348)

    def test_edited_sample_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'evidence'
            shutil.copytree(STUDY, root)
            p = root / 'gpt-wiki-v4-greedy-00.json'
            p.write_bytes(p.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify(root)

    def test_missing_sample_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'evidence'
            shutil.copytree(STUDY, root)
            (root / 'gpt-wiki-v4-greedy-00.json').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing evidence'):
                verify(root)

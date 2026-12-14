"""The demos prefer gpt-wiki-v5 for continuation (gpt-wiki-v4, v3, then v2, without it), read the first
installed reference index and decode greedily."""

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from inference.defaults import app_settings, default_continuation_bundle
from inference.grounding import installed_reference
from train.common import write_json


class DefaultBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.models = Path(temporary.name)

    def install(self, *names):
        for name in names:
            write_json(self.models / name / 'bundle.json', {'format': 'mini-gpt-inference-v1'})

    def test_prefers_the_wiki_bundle(self):
        self.install('gpt-quality-v3', 'gpt-wiki-v4')
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-wiki-v4')
        self.install('gpt-wiki-v5')
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-wiki-v5')

    def test_falls_back_to_v3_then_v2(self):
        self.install('gpt-quality-v3', 'gpt-large-v2')
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-quality-v3')
        (self.models / 'gpt-wiki-v4').mkdir()  # a folder without bundle.json is not installed
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-quality-v3')

    def test_without_any_bundle_names_the_last_fallback(self):
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-large-v2')


class ReferenceOrderTests(unittest.TestCase):
    def test_the_first_installed_index_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            new, old = Path(folder) / 'new', Path(folder) / 'old'
            with mock.patch('inference.grounding.INDEX_ORDER', (new, old)):
                self.assertIsNone(installed_reference())
                write_json(old / 'index.json', {})
                self.assertEqual(installed_reference(), old)
                write_json(new / 'index.json', {})
                self.assertEqual(installed_reference(), new)
                self.assertEqual(installed_reference(old), old)


class AppSettingsTests(unittest.TestCase):
    def test_matches_the_profile_chosen_on_dev(self):
        # The "greedy-norep" profile measured on the wiki-eval-v1 dev prompts with gpt-wiki-v4.
        measured = {
            "temperature": 0.8,
            "top_k": 0,
            "top_p": 1.0,
            "greedy": True,
            "context_length": 256,
            "repetition_penalty": 1.15,
            "no_repeat_ngram_size": 3,
            "valid_utf8": True,
            "heal_trailing_space": True,
            "repetition_scope": "sequence",
            "stop_at_sentence_end": True,
            "subject_contrast": 0.0,
        }
        # Added with the passage-following study: three rules that act only with a passage before the
        # prompt, and 64 new tokens at most where the profile had 48.
        measured.update(passage_ngrams=True, passage_number_context=3, passage_follow=2.0, max_new_tokens=64)
        settings = asdict(app_settings(256))
        self.assertEqual({key: settings[key] for key in measured}, measured)

    def test_options(self):
        settings = app_settings(128, max_new_tokens=20, stop_at_sentence_end=False, use_kv_cache=True)
        self.assertEqual((settings.context_length, settings.max_new_tokens), (128, 20))
        self.assertFalse(settings.stop_at_sentence_end)
        self.assertTrue(settings.use_kv_cache and settings.greedy)


if __name__ == '__main__':
    unittest.main()

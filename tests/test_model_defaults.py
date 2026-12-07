"""The demos prefer gpt-wiki-v4 for continuation and fall back to the course bundles without it."""

from pathlib import Path
import tempfile
import unittest

from inference.defaults import CONTINUATION_ORDER, GUI_ORDER, default_continuation_bundle, first_available
from train.common import write_json


class FirstAvailableTests(unittest.TestCase):
    def test_follows_the_order(self):
        names = ['gpt-large-v2', 'gpt-quality-v3', 'gpt-wiki-v4']
        self.assertEqual(first_available(names, CONTINUATION_ORDER), 'gpt-wiki-v4')
        self.assertEqual(first_available(names[:2], CONTINUATION_ORDER), 'gpt-quality-v3')

    def test_instruction_bundles_open_first_in_the_gui(self):
        names = ['gpt-instruction-v4', 'gpt-quality-v3', 'gpt-wiki-v4']
        self.assertEqual(first_available(names, GUI_ORDER), 'gpt-instruction-v4')
        self.assertEqual(first_available(names[1:], GUI_ORDER), 'gpt-wiki-v4')

    def test_unknown_names_keep_the_first_one(self):
        self.assertEqual(first_available(['lstm-v2', 'other'], GUI_ORDER), 'lstm-v2')
        self.assertIsNone(first_available([], GUI_ORDER))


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

    def test_falls_back_to_v3_then_v2(self):
        self.install('gpt-quality-v3', 'gpt-large-v2')
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-quality-v3')
        (self.models / 'gpt-wiki-v4').mkdir()  # a folder without bundle.json is not installed
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-quality-v3')

    def test_without_any_bundle_names_the_last_fallback(self):
        self.assertEqual(default_continuation_bundle(self.models), self.models / 'gpt-large-v2')


if __name__ == '__main__':
    unittest.main()

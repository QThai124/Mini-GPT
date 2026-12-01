import tempfile
import unittest
from pathlib import Path

from scripts.package_contents import is_product_source, validate_files


class PackageContentsTests(unittest.TestCase):
    def test_unlisted_documents_and_root_files_are_not_exported(self):
        for name in ('docs/draft.md', 'notes.md', '.gitignore', '.git/config',
                     'notes/docs/DEMO.md', 'docs/archive/DEMO.md', 'scripts/__pycache__/a.py'):
            with self.subTest(name=name):
                self.assertFalse(is_product_source(name))
        for name in ('README.md', 'docs/DEMO.md', 'train/trainer.py', 'configs/model.json', 'report/mini-gpt.tex'):
            self.assertTrue(is_product_source(name))

    def test_file_validation_rejects_missing_and_parent_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'README.md').write_text('test', encoding='utf-8')
            validate_files(root, ['README.md'])
            for name in ('missing.txt', '../README.md', str(root/'README.md')):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    validate_files(root, [name])

    def test_directory_is_not_accepted_as_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'docs').mkdir()
            with self.assertRaises(ValueError):
                validate_files(root, ['docs'])


if __name__ == '__main__':
    unittest.main()

from pathlib import Path
import tempfile
import unittest

from inference.results import suggested_result_path


class ResultTests(unittest.TestCase):
    def test_suggested_paths_are_distinct_and_named_by_kind(self):
        with tempfile.TemporaryDirectory() as folder:
            a = suggested_result_path(folder=folder, kind='reference')
            b = suggested_result_path(folder=folder, kind='reference')
            self.assertNotEqual(a, b)
            for path in (a, b):
                self.assertEqual(path.parent, Path(folder).resolve())
                self.assertTrue(path.name.startswith('reference-'))
                self.assertEqual(path.suffix, '.json')

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            suggested_result_path(kind='other')


if __name__ == '__main__':
    unittest.main()

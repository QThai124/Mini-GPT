"""The bundle re-score refuses test splits and never writes into an existing folder."""

import tempfile
import unittest
from pathlib import Path

from scripts.analysis.verify_bundles import verify


class VerifyBundleTests(unittest.TestCase):
    def test_refuses_test_splits_and_existing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                verify(root, root / 'new', {}, ['val', 'test_new'])
            self.assertFalse((root / 'new').exists())
            (root / 'old').mkdir()
            with self.assertRaises(FileExistsError):
                verify(root, root / 'old', {}, ['val'])


if __name__ == '__main__':
    unittest.main()

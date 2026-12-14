"""Preparing a baseline must not silently open held-out test data."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data.run_ngram_baseline import main


class ValidationOnlyTests(unittest.TestCase):
    def test_selection_saves_model_without_reading_test(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'baseline'

            def counts(split, *args):
                if split == 'test':
                    self.fail('Held-out test was opened during preparation')
                return Counter({(0, 5): 2, (5, 1): 2})

            args = [
                'baseline',
                '--manifest',
                'outputs/v2-grouped/manifest.json',
                '--output-dir',
                str(output),
                '--validation-only',
            ]
            with patch('sys.argv', args), patch('data.run_ngram_baseline.read_counts', side_effect=counts):
                main()
            self.assertTrue((output / 'bigram.json.gz').is_file())
            self.assertTrue((output / 'validation.json').is_file())
            self.assertFalse((output / 'test.json').exists())
            self.assertFalse((output / 'generation.json').exists())

    def test_stale_test_results_cannot_survive_in_validation_only_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'test.json').write_text('old evidence', encoding='utf-8')
            args = [
                'baseline',
                '--manifest',
                'outputs/v2-grouped/manifest.json',
                '--output-dir',
                folder,
                '--validation-only',
            ]
            with patch('sys.argv', args), self.assertRaises(FileExistsError):
                main()


if __name__ == '__main__':
    unittest.main()

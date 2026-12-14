from pathlib import Path
import json
import shutil
import tempfile
import unittest

from scripts.analysis.reproduce_course_tables import reproduce


class CourseTablesTests(unittest.TestCase):
    def test_rejects_validation_or_training_corruption_before_writing(self):
        source = Path(__file__).resolve().parents[1] / 'outputs/multiseed-5090/lstm-seed42'
        cases = [
            ('validation', 'tokenizer_sha256', 'different'),
            ('validation', 'seed', 43),
            ('validation', 'step', 9000),
            ('validation', 'perplexity', 1),
            ('summary', 'provenance', {'source_sha256': 'different'}),
        ]
        for filename, key, value in cases:
            with self.subTest(file=filename, key=key), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                folder = root / 'outputs/multiseed-5090/lstm-seed42'
                folder.mkdir(parents=True)
                for name in ('test', 'validation', 'summary'):
                    shutil.copyfile(source / f'{name}.json', folder / f'{name}.json')
                path = folder / f'{filename}.json'
                data = json.loads(path.read_text())
                if isinstance(value, dict):
                    data[key].update(value)
                else:
                    data[key] = value
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    reproduce(root, root / 'result')
                self.assertFalse((root / 'result').exists())

    def test_recomputes_all_runs_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'tables'
            result = reproduce(Path(__file__).resolve().parents[1], target)
            self.assertEqual(result['runs'], 12)
            digest = (target / 'verification.json').read_bytes()
            with self.assertRaises(FileExistsError):
                reproduce(Path(__file__).resolve().parents[1], target)
            self.assertEqual((target / 'verification.json').read_bytes(), digest)

    def test_rejects_mixed_tokenizer_before_writing(self):
        source = Path(__file__).resolve().parents[1] / 'outputs/multiseed-5090'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for seed in (42, 43):
                folder = root / 'outputs/multiseed-5090' / f'lstm-seed{seed}'
                folder.mkdir(parents=True)
                for name in ('test', 'validation', 'summary'):
                    shutil.copyfile(source / f'lstm-seed{seed}/{name}.json', folder / f'{name}.json')
            path = root / 'outputs/multiseed-5090/lstm-seed43/test.json'
            data = json.loads(path.read_text())
            data['tokenizer_sha256'] = 'different'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'Mixed evaluation provenance'):
                reproduce(root, root / 'result')
            self.assertFalse((root / 'result').exists())

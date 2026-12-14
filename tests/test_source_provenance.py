import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from train.common import source_provenance


class SourceProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for folder in ('data', 'models', 'train', 'evaluate', 'scripts', 'inference', 'configs', 'runs', 'docs'):
            (self.root / folder).mkdir()
        for folder in ('data', 'models', 'train', 'evaluate', 'scripts', 'inference'):
            (self.root / folder / 'example.py').write_bytes(b'original\n')
        (self.root / 'configs/model.json').write_bytes(b'{"layers": 1}\n')
        (self.root / 'requirements.txt').write_bytes(b'torch==2.10.0\n')
        (self.root / 'pyproject.toml').write_bytes(b'[project]\n')
        self.git = patch('train.common.subprocess.check_output', return_value='')
        self.git.start()
        self.addCleanup(self.git.stop)

    def test_legacy_hash_preserves_original_algorithm_and_result_shape(self):
        digest = hashlib.sha256()
        for folder in ('data', 'models', 'train', 'evaluate', 'scripts'):
            path = self.root / folder / 'example.py'
            digest.update(f'{folder}/example.py'.encode() + b'\0')
            digest.update(path.read_bytes())
        before = source_provenance(self.root)
        self.assertEqual(before['source_sha256'], digest.hexdigest())
        self.assertNotIn('source_hash_schema', before)
        (self.root / 'inference/example.py').write_bytes(b'changed\n')
        (self.root / 'configs/model.json').write_bytes(b'{"layers": 2}\n')
        self.assertEqual(source_provenance(self.root), before)

    def test_strict_hash_detects_runtime_config_dependency_changes_and_deletion(self):
        before = source_provenance(self.root, schema=2)
        self.assertEqual(before['source_hash_schema'], 2)
        for relative in ('inference/example.py', 'configs/model.json', 'requirements.txt', 'pyproject.toml'):
            path = self.root / relative
            original = path.read_bytes()
            path.write_bytes(original + b'changed')
            self.assertNotEqual(source_provenance(self.root, schema=2), before)
            path.write_bytes(original)
            path.unlink()
            self.assertNotEqual(source_provenance(self.root, schema=2), before)
            path.write_bytes(original)
        self.assertEqual(source_provenance(self.root, schema=2), before)
        (self.root / 'inference/new.py').write_bytes(b'new')
        self.assertNotEqual(source_provenance(self.root, schema=2), before)

    def test_writing_logs_and_docs_does_not_invalidate_input_lock(self):
        before = source_provenance(self.root, schema=2)
        (self.root / 'runs/progress.json').write_bytes(b'{"stage": "training"}')
        (self.root / 'docs/notes.md').write_bytes(b'Example documentation')
        self.assertEqual(source_provenance(self.root, schema=2), before)
        with self.assertRaisesRegex(ValueError, 'Unknown source hash schema'):
            source_provenance(self.root, schema=3)


if __name__ == '__main__':
    unittest.main()

from pathlib import Path
import tempfile
import unittest

from scripts.analysis.verify_course_models import reference_path


class CourseReferenceTests(unittest.TestCase):
    def test_v3_uses_committed_evidence_when_runtime_folder_is_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            suffix = Path('runs/quality-v3-plateau/phase-8-context-256/validation-matched-batch.json')
            evidence = root / 'outputs/quality-v3/evidence' / suffix
            evidence.parent.mkdir(parents=True)
            evidence.write_text('{}')
            self.assertEqual(reference_path(root, 'gpt-quality-v3', None), evidence)
            original = root / suffix
            original.parent.mkdir(parents=True)
            original.write_text('{}')
            self.assertEqual(reference_path(root, 'gpt-quality-v3', None), original)

    def test_explicit_reference_directory_never_falls_back(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                reference_path('.', 'gpt-large-v2', 'gpt_large', Path(folder))


if __name__ == '__main__':
    unittest.main()

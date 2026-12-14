import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import demo


class DemoCliTests(unittest.TestCase):
    def run_demo(self, *arguments):
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["demo", *arguments]),
            contextlib.redirect_stderr(stderr),
            patch.object(demo, "InferenceEngine") as engine,
            self.assertRaises(SystemExit) as stop,
        ):
            demo.main()
        return stop.exception.code, stderr.getvalue(), engine

    def test_missing_bundle_points_to_the_setup_guide(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder) / "gpt-wiki-v4"
            code, message, engine = self.run_demo("--bundle", str(bundle))
        self.assertEqual(code, 2)
        self.assertIn("Không tìm thấy mô hình", message)
        self.assertIn("START_HERE.md", message)
        self.assertNotIn("Errno", message)
        engine.assert_not_called()


if __name__ == "__main__":
    unittest.main()

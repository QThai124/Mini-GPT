"""Headless inference and desktop dependencies are checked separately."""

from contextlib import redirect_stdout
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.doctor import main


class DoctorTests(unittest.TestCase):
    def check_without_tk(self, require_gui):
        original_import = importlib.import_module

        def import_without_tk(name, *args, **kwargs):
            if name == 'tkinter':
                raise ModuleNotFoundError("No module named 'tkinter'")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            argv = [
                'doctor',
                '--models',
                str(Path(directory) / 'models'),
                '--knowledge',
                str(Path(directory) / 'knowledge'),
            ]
            if require_gui:
                argv.append('--require-gui')
            output = io.StringIO()
            with (
                patch('sys.argv', argv),
                patch('scripts.doctor.importlib.import_module', side_effect=import_without_tk),
                redirect_stdout(output),
            ):
                if require_gui:
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 1)
                else:
                    main()
            return json.loads(output.getvalue())

    def test_headless_cli_reports_missing_gui_without_blocking(self):
        result = self.check_without_tk(False)
        self.assertFalse(result['gui_dependency_available'])
        self.assertEqual(result['errors'], [])
        self.assertTrue(any('tkinter' in warning for warning in result['warnings']))
        self.assertEqual(result['bundles'], [])

    def test_desktop_requirement_fails_when_tk_is_missing(self):
        result = self.check_without_tk(True)
        self.assertFalse(result['gui_dependency_available'])
        self.assertTrue(any('tkinter' in error for error in result['errors']))


if __name__ == '__main__':
    unittest.main()

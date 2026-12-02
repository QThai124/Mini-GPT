"""Desktop demo keeps decoding choices consistent when switching models."""

from pathlib import Path
import tempfile
import unittest

try:
    import tkinter as tk
    _root = tk.Tk(); _root.destroy()
    HAS_DISPLAY = True
except Exception:  # no Tk or no display
    HAS_DISPLAY = False

from train.common import write_json


@unittest.skipUnless(HAS_DISPLAY, 'Tk display required')
class DemoGuiTests(unittest.TestCase):
    def setUp(self):
        from scripts.demo_gui import DemoApp
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        models = Path(self.temporary.name)
        for name, task in (('a-continuation', 'next_token'), ('b-instruction', 'multitask_instruction')):
            write_json(models / name / 'bundle.json', {'task': task, 'model_config': {'context_length': 128}})
        self.root = tk.Tk(); self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.app = DemoApp(self.root, models)

    def select(self, name):
        self.app.model.set(name); self.app.model_changed()

    def test_instruction_greedy_does_not_leak_into_continuation(self):
        self.select('a-continuation')
        self.app.mode.set('Nguyên bản')
        self.select('b-instruction')
        self.assertEqual(self.app.mode.get(), 'Greedy')
        self.assertEqual(str(self.app.decode_modes.cget('state')), 'disabled')
        self.assertEqual(str(self.app.sentence_toggle.cget('state')), 'disabled')
        self.select('b-instruction')  # reselecting must not overwrite the saved mode
        self.select('a-continuation')
        self.assertEqual(self.app.mode.get(), 'Nguyên bản')
        self.assertEqual(str(self.app.decode_modes.cget('state')), 'readonly')

    def test_default_continuation_mode_is_restored(self):
        self.select('b-instruction')
        self.select('a-continuation')
        self.assertEqual(self.app.mode.get(), 'Ít lặp, UTF-8 hợp lệ')
        self.assertTrue(self.app.sentence_stop.get())

    def test_preset_replaces_prompt(self):
        from scripts.demo_gui import PROMPT_PRESETS
        self.select('a-continuation')
        label = next(iter(PROMPT_PRESETS))
        self.app.preset.set(label); self.app.preset_selected()
        self.assertEqual(self.app.prompt.get('1.0', 'end-1c'), PROMPT_PRESETS[label])


if __name__ == '__main__':
    unittest.main()

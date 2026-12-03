"""Desktop demo keeps decoding choices consistent when switching models."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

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

    def test_continuation_worker_uses_engine_cache_policy(self):
        self.select('a-continuation')
        for cache_enabled in (True, False):
            with self.subTest(cache_enabled=cache_enabled):
                engine = Mock(use_kv_cache=cache_enabled)
                engine.complete.return_value = {'example': 'worker result'}
                self.app.engines['a-continuation'] = engine
                self.app.generate()
                kind, value, _ = self.app.events.get(timeout=5)
                self.assertEqual(kind, 'result', value)
                settings = engine.complete.call_args.args[1]
                self.assertEqual(settings.use_kv_cache, cache_enabled)
                self.assertTrue(settings.stop_at_sentence_end)
                for control, state in self.app.request_control_states:
                    control.configure(state=state)

    def test_course_demo_accepts_parent_without_exposing_instruction_models(self):
        from scripts.demo_gui import DemoApp
        models = Path(self.temporary.name)
        write_json(models / 'gpt-continuation-6x512' / 'bundle.json',
                   {'task': 'next_token', 'model_config': {'context_length': 256}})
        root = tk.Tk(); root.withdraw(); self.addCleanup(root.destroy)
        app = DemoApp(root, models, course=True)
        self.assertEqual(list(app.bundles), ['gpt-continuation-6x512'])
        self.assertEqual(app.model.get(), 'gpt-continuation-6x512')

    def test_changing_selector_does_not_relabel_previous_output(self):
        self.select('a-continuation')
        result = {'bundle': 'LSTM-v2', 'text': 'Văn bản từ LSTM', 'new_token_ids': [3],
                  'context_truncated': False, 'stop': 'eos', 'config': {'seed': 42}}
        self.app.request_control_states = []
        self.app.events.put(('result', result, 0.2))
        self.app.poll()
        self.select('b-instruction')
        self.assertEqual(self.app.output_label.cget('text'), 'Văn bản sinh · LSTM-v2')
        self.assertEqual(self.app.output.get('1.0', 'end-1c'), result['text'])
        self.assertIs(self.app.result, result)


if __name__ == '__main__':
    unittest.main()

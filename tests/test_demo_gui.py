"""Desktop app: one continuation model, fixed greedy decoding, source passage, out-of-domain warning."""

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

try:
    import tkinter as tk

    _root = tk.Tk()
    _root.destroy()
    HAS_DISPLAY = True
except Exception:  # no Tk or no display
    HAS_DISPLAY = False

from inference.defaults import app_settings
from train.common import write_json


class FakeEngine:
    use_kv_cache = True

    def __init__(self):
        self.calls = []

    def check_prompt(self, prompt):
        return None

    def complete(self, prompt, config, *, cancel_event=None):
        self.calls.append((prompt, config))
        return {
            'text': prompt + ' thủ đô.',
            'config': asdict(config),
            'context_truncated': False,
            'stop': 'sentence_end',
            'new_token_ids': [5, 6],
        }


class FakeGrounding:
    def __init__(self, source):
        self.source, self.calls = source, []

    def complete(self, engine, prompt, config, *, cancel_event=None):
        self.calls.append((prompt, config))
        result = engine.complete(prompt, config, cancel_event=cancel_event)
        result["grounding"] = {"subjects": ["Hà Nội"], "source": self.source}
        return result


@unittest.skipUnless(HAS_DISPLAY, 'Tk display required')
class DemoGuiTests(unittest.TestCase):
    def setUp(self):
        from scripts.demo_gui import DemoApp

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.bundle = Path(temporary.name) / 'gpt-wiki-v4'
        write_json(self.bundle / 'bundle.json', {'task': 'next_token', 'model_config': {'context_length': 256}})
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.app = DemoApp(self.root, self.bundle)

    def test_one_model_and_no_extra_tools(self):
        self.assertEqual(self.app.model_name, 'gpt-wiki-v4')
        self.assertEqual(str(self.app.start.cget('text')), 'Viết tiếp')
        self.assertTrue(self.app.sentence_stop.get())
        for removed in ('models', 'mode', 'preset', 'next_button', 'distribution', 'source_button', 'temperature'):
            self.assertFalse(hasattr(self.app, removed), removed)

    def test_request_uses_the_app_decoding(self):
        prompt, settings = self.app.read_request()
        self.assertEqual(prompt, 'Hà Nội là')
        self.assertEqual(settings, app_settings(256))
        self.app.tokens.set('20')
        self.app.sentence_stop.set(False)
        _, settings = self.app.read_request()
        self.assertEqual(settings, app_settings(256, max_new_tokens=20, stop_at_sentence_end=False))

    def test_request_limits(self):
        for value in ('300', '0', 'abc'):
            self.app.tokens.set(value)
            with self.assertRaises(ValueError):
                self.app.read_request()

    def test_worker_runs_the_engine_with_its_cache_setting(self):
        engine = self.app.engine_instance = FakeEngine()
        self.app.generate()
        kind, result, _ = self.app.events.get(timeout=10)
        self.assertEqual(kind, 'result')
        ((prompt, config),) = engine.calls
        self.assertEqual(prompt, 'Hà Nội là')
        self.assertTrue(config.greedy and config.use_kv_cache and config.stop_at_sentence_end)
        self.assertEqual(str(self.app.start.cget('state')), 'disabled')
        self.app.events.put((kind, result, 0.1))
        self.app.poll()
        self.assertEqual(self.app.output.get('1.0', 'end-1c'), 'Hà Nội là thủ đô.')
        self.assertEqual(str(self.app.start.cget('state')), 'normal')
        self.assertEqual(str(self.app.prompt.cget('state')), 'normal')
        self.assertIn('2 token mới', self.app.status.get())
        self.assertIn('hết câu', self.app.status.get())

    def test_worker_reads_the_source_passage_when_an_index_is_set(self):
        engine = self.app.engine_instance = FakeEngine()
        source = {"title": "Hà Nội", "url": "https://vi.wikipedia.org/wiki/H%C3%A0_N%E1%BB%99i"}
        grounding = self.app.grounding_instance = FakeGrounding(source)
        self.app.reference = Path("index")
        self.app.generate()
        kind, result, _ = self.app.events.get(timeout=10)
        self.assertEqual(kind, 'result')
        self.assertEqual(len(grounding.calls), 1)
        self.assertEqual(len(engine.calls), 1)
        self.app.events.put((kind, result, 0.1))
        self.app.poll()
        self.assertIn('dựa trên đoạn đầu bài Wikipedia «Hà Nội»', self.app.status.get())

    def test_source_note(self):
        self.assertEqual(self.app.source_note({}), '')
        self.assertIn(
            'không có bài Wikipedia «Ông Ba»',
            self.app.source_note({'grounding': {'subjects': ['Ông Ba'], 'source': None}}),
        )
        self.assertIn('không nhận ra chủ thể', self.app.source_note({'grounding': {'subjects': [], 'source': None}}))
        shared = {'name': 'Sao Thử', 'titles': ['Sao Thử (phim)', 'Sao Thử (xã)']}
        self.assertEqual(
            self.app.source_note({'grounding': {'subjects': ['Sao Thử'], 'source': None, 'shared_name': shared}}),
            ' · «Sao Thử» là tên của nhiều bài Wikipedia (như «Sao Thử (phim)», «Sao Thử (xã)»); '
            'gõ đủ tên bài để tra, mô hình tự viết',
        )
        self.app.grounding_error = 'checksum'
        self.assertIn('không mở được kho Wikipedia', self.app.source_note({}))

    def test_out_of_domain_warning_leads_the_status_line(self):
        check = {
            'tokens': 8,
            'mean_nll': 6.5,
            'threshold': 6.0,
            'quantile': 0.95,
            'reasons': ['surprising'],
            'out_of_domain': True,
        }
        result = {
            'text': 'hom nay',
            'config': {'context_length': 256},
            'context_truncated': False,
            'stop': 'eos',
            'new_token_ids': [5],
        }
        self.app.events.put(('result', {**result, 'prompt_check': check}, 0.1))
        self.app.poll()
        self.assertTrue(self.app.status.get().startswith('⚠ Đoạn mở đầu khác kiểu văn bản'))
        self.assertIn('1 token mới', self.app.status.get())
        self.app.events.put(
            ('result', {**result, 'prompt_check': {**check, 'reasons': [], 'out_of_domain': False}}, 0.1)
        )
        self.app.poll()
        self.assertTrue(self.app.status.get().startswith('1 token mới'))

    def test_missing_bundle_is_reported(self):
        from scripts.demo_gui import DemoApp

        with self.assertRaises(FileNotFoundError):
            DemoApp(self.root, self.bundle.parent / 'absent')

    def test_continuation_worker_uses_engine_cache_policy(self):
        for cache_enabled in (True, False):
            with self.subTest(cache_enabled=cache_enabled):
                engine = FakeEngine()
                engine.use_kv_cache = cache_enabled
                self.app.engine_instance = engine
                self.app.generate()
                kind, value, _ = self.app.events.get(timeout=5)
                self.assertEqual(kind, 'result', value)
                settings = engine.calls[0][1]
                self.assertEqual(settings.use_kv_cache, cache_enabled)
                self.assertTrue(settings.stop_at_sentence_end)
                for control, state in self.app.request_control_states:
                    control.configure(state=state)

    def test_explicit_bundle_accepts_parent(self):
        from scripts.demo_gui import DemoApp

        models = self.bundle.parent
        write_json(
            models / 'gpt-continuation-6x512' / 'bundle.json',
            {'task': 'next_token', 'model_config': {'context_length': 256}},
        )
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = DemoApp(root, models / 'gpt-continuation-6x512', parent=root)
        self.assertEqual(app.model_name, 'gpt-continuation-6x512')

    def test_output_label_preserves_result_origin(self):
        result = {
            'bundle': 'LSTM-v2',
            'text': 'Văn bản từ LSTM',
            'new_token_ids': [3],
            'context_truncated': False,
            'stop': 'eos',
            'config': {'seed': 42},
        }
        self.app.request_control_states = []
        self.app.events.put(('result', result, 0.2))
        self.app.poll()
        self.app.tokens.set('20')
        self.assertEqual(self.app.output_label.cget('text'), 'Văn bản sinh · LSTM-v2')
        self.assertEqual(self.app.output.get('1.0', 'end-1c'), result['text'])
        self.assertIs(self.app.result, result)


if __name__ == '__main__':
    unittest.main()

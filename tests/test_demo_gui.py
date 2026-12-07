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

ROW = dict(partial_utf8=False, special=False, greedy_choice=False)
DISTRIBUTION = {
    'raw_entropy_nats': 1.2, 'processed_entropy_nats': 0.3, 'processed_support': 2,
    'raw_mass_removed': 0.2, 'selection': 'argmax', 'healed_ascii_spaces': 0,
    'tokens': [
        {**ROW, 'token_id': 5, 'text': ' Việt', 'raw_probability': 0.606, 'raw_rank': 1,
         'processed_probability': 0.941, 'processed_rank': 1, 'greedy_choice': True},
        {**ROW, 'token_id': 6, 'text': 'Hà', 'raw_probability': 0.145, 'raw_rank': 2,
         'processed_probability': 0.0, 'processed_rank': None},
        {**ROW, 'token_id': 1, 'text': '<eos>', 'special': True, 'raw_probability': 0.05, 'raw_rank': 3,
         'processed_probability': 0.059, 'processed_rank': 2},
    ],
}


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

    def test_next_token_view_only_for_continuation_models(self):
        self.select('a-continuation')
        self.assertEqual(str(self.app.next_button.cget('state')), 'normal')
        self.app.show_distribution(DISTRIBUTION)
        self.assertTrue(self.app.distribution_box.winfo_manager())
        self.select('b-instruction')
        self.assertEqual(str(self.app.next_button.cget('state')), 'disabled')
        self.assertFalse(self.app.distribution_box.winfo_manager())

    def test_next_token_table_marks_choice_and_removed_tokens(self):
        self.select('a-continuation')
        self.app.show_distribution(DISTRIBUTION)
        rows = [self.app.distribution.item(item) for item in self.app.distribution.get_children()]
        self.assertEqual([row['values'][1] for row in rows], ['␣Việt', 'Hà', '<eos>'])
        self.assertEqual([row['tags'] for row in rows], [['chosen'], ['removed'], ''])
        self.assertEqual(rows[0]['values'][2:], ['60.60%', '94.10%'])
        title = self.app.distribution_title.get()
        self.assertIn('Entropy thô 1.20 nat', title)
        self.assertIn('Greedy chọn', title)

    def test_generation_result_refreshes_open_table(self):
        self.select('a-continuation')
        self.app.request_control_states = []
        later = {**DISTRIBUTION, 'raw_entropy_nats': 2.5, 'tokens': DISTRIBUTION['tokens'][:1]}
        self.app.events.put(('result', {'text': 'Hà Nội là thủ đô', 'config': {'context_length': 128, 'seed': 42},
                                        'context_truncated': False, 'stop': 'eos', 'new_token_ids': [5],
                                        'next_token': later}, 0.1))
        self.app.poll()
        self.assertEqual(len(self.app.distribution.get_children()), 1)
        self.assertIn('2.50 nat', self.app.distribution_title.get())
        self.assertEqual(self.app.result['next_token'], later)

    def test_out_of_domain_warning_leads_the_status_line(self):
        self.select('a-continuation')
        self.app.request_control_states = []
        check = {'tokens': 8, 'mean_nll': 6.5, 'threshold': 6.0, 'quantile': 0.95,
                 'reasons': ['surprising'], 'out_of_domain': True}
        result = {'text': 'hom nay', 'config': {'context_length': 128, 'seed': 42}, 'context_truncated': False,
                  'stop': 'eos', 'new_token_ids': [5]}
        self.app.events.put(('result', {**result, 'prompt_check': check}, 0.1))
        self.app.poll()
        self.assertTrue(self.app.status.get().startswith('⚠ Đoạn mở đầu khác kiểu văn bản'))
        self.assertIn('1 token mới', self.app.status.get())
        self.app.events.put(('result', {**result, 'prompt_check': {**check, 'reasons': [], 'out_of_domain': False}},
                             0.1))
        self.app.poll()
        self.assertTrue(self.app.status.get().startswith('1 token mới'))

    def test_preset_replaces_prompt(self):
        from scripts.demo_gui import PROMPT_PRESETS
        self.select('a-continuation')
        label = next(iter(PROMPT_PRESETS))
        self.app.preset.set(label); self.app.preset_selected()
        self.assertEqual(self.app.prompt.get('1.0', 'end-1c'), PROMPT_PRESETS[label])

    def test_source_lookup_is_offered_only_with_a_reference_index(self):
        self.assertFalse(self.app.source_button.winfo_manager())
        self.app.lookup_source()  # nothing to call yet
        asked = []
        self.app.enable_source_lookup(asked.append)
        self.assertTrue(self.app.source_button.winfo_manager())
        self.app.prompt.delete('1.0', 'end'); self.app.prompt.insert('1.0', 'Sao Thổ là hành tinh')
        self.app.lookup_source()
        self.app.prompt.delete('1.0', 'end'); self.app.prompt.insert('1.0', '  ')
        self.app.lookup_source()
        self.assertEqual(asked, ['Sao Thổ'])


@unittest.skipUnless(HAS_DISPLAY, 'Tk display required')
class DefaultModelTests(unittest.TestCase):
    def open(self, names, *, course=False):
        from scripts.demo_gui import DemoApp
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        for name in names:
            write_json(Path(temporary.name) / name / 'bundle.json', {'task': 'next_token', 'model_config': {'context_length': 256}})
        root = tk.Tk(); root.withdraw()
        self.addCleanup(root.destroy)
        return DemoApp(root, temporary.name, course=course)

    def test_wiki_bundle_opens_first_outside_course_mode(self):
        app = self.open(['gpt-large-v2', 'gpt-quality-v3', 'gpt-wiki-v4'])
        self.assertEqual(app.model.get(), 'gpt-wiki-v4')

    def test_course_mode_keeps_the_five_course_bundles(self):
        app = self.open(['gpt-large-v2', 'gpt-quality-v3', 'gpt-wiki-v4'], course=True)
        self.assertEqual(app.model.get(), 'gpt-quality-v3')
        self.assertNotIn('gpt-wiki-v4', app.bundles)


class PromptSubjectTests(unittest.TestCase):
    def test_subject_is_the_text_before_la(self):
        from scripts.demo_gui import prompt_subject
        self.assertEqual(prompt_subject('Hà Nội là'), 'Hà Nội')
        self.assertEqual(prompt_subject('Sông Hồng  là con sông'), 'Sông Hồng')
        self.assertEqual(prompt_subject('Lào là một quốc gia'), 'Lào')
        self.assertEqual(prompt_subject('Theo Sở Y tế Hà Nội,'), 'Theo Sở Y tế Hà Nội')
        self.assertEqual(prompt_subject('Hà Nội lànhững'), 'Hà Nội lànhững')


if __name__ == '__main__':
    unittest.main()

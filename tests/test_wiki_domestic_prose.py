import unittest
from data.wiki_domestic_prose import domestic_intro, residual_reason, select_windows


class DomesticWikiTests(unittest.TestCase):
    def test_topic_requires_early_retained_intro(self):
        def article(text, start=0):
            return dict(windows=[dict(text=text, source_span=[start, start + len(text)])])

        self.assertTrue(domestic_intro(article('Đây là một trường học tại Việt Nam.')))
        self.assertFalse(domestic_intro(article('Việt Nam', start=500)))
        self.assertFalse(domestic_intro(article('Đây là trường học tại Pháp.')))
        self.assertFalse(domestic_intro(article('x' * 1600 + 'Việt Nam')))
        self.assertFalse(domestic_intro(dict(windows=[])))

    def test_reject_whole_window_without_rewriting_or_joining(self):
        windows = [
            dict(text='Lịch sử Việt Nam.', source_span=[0, 17]),
            dict(text='Dân số dân số tăng.', source_span=[20, 38]),
            dict(text='Câu cuối.', source_span=[40, 49]),
        ]
        kept, reasons = select_windows(dict(windows=windows))
        self.assertEqual(kept, [windows[0], windows[2]])
        self.assertEqual(reasons, {'adjacent_repeated_two_words': 1})
        self.assertIsNone(residual_reason('Người thợ từ từ bước vào phòng.'))
        self.assertEqual(residual_reason('Kiến \u200btrúc.'), 'invisible_format_control')


if __name__ == '__main__':
    unittest.main()

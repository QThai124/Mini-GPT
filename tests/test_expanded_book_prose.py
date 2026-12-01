import unittest
from data.expanded_book_prose import book_identity, book_split, multiple_tone_words, reject_expanded_window
from data.book_prose import normalize_book


class ExpandedBookTests(unittest.TestCase):
    def test_real_ocr_failure_is_rejected_without_corrupting_good_vietnamese(self):
        clean = 'Cậu bé bước vào nhà. Mẹ đưa cho cậu một bát cháo nóng. Cậu ngồi xuống ghế rồi ăn chậm rãi. ' * 4
        self.assertEqual(multiple_tone_words(clean), [])
        self.assertEqual(multiple_tone_words('Con mệt quá rồị, không thể nói nên lờị.'), ['rồị', 'lờị'])
        self.assertEqual(reject_expanded_window(clean.replace('vào', 'rồị', 1)), 'multiple_tone_ocr')

    def test_group_id_ignores_case_punctuation_and_spacing(self):
        a = book_identity(normalize_book('Tên Sách — Tác Giả  Chào mừng các bạn đọc.'))
        b = book_identity(normalize_book('tên sách tác giả Chào mừng các bạn đọc bản khác.'))
        self.assertEqual(a[0], b[0])
        self.assertEqual(book_split(a[0]), book_split(b[0]))
        self.assertIsNone(book_identity('An ordinary paragraph without a known source header.'))

    def test_stage_script_is_not_mistaken_for_prose(self):
        text = ('HẢI: Tôi muốn nói chuyện. LAN: Chúng ta hãy ngồi xuống. MINH: Tôi cũng muốn nghe. ' * 5)
        self.assertEqual(reject_expanded_window(text), 'stage_script')


if __name__ == '__main__':
    unittest.main()

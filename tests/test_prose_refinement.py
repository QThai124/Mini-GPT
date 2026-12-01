import unittest
from data.prepare_quality_v5e10_corpus import rejection_reasons


class ProseRefinementTests(unittest.TestCase):
    def test_missing_measurement_is_distinguished_from_complete_fact(self):
        for text in ('Thành phố có diện tích km2, dân số là người.',
                     'Khu vực có diện tích và bao gồm rừng lâu năm.',
                     'Theo điều tra, dân số đạt người.'):
            self.assertTrue(rejection_reasons(text))
        for text in ('Thành phố có diện tích 42,5 km², dân số là 1200 người.',
                     'Nghiên cứu diện tích và dân số người Việt được thực hiện.',
                     'Đơn vị diện tích km² được dùng trong bảng.'):
            self.assertEqual(rejection_reasons(text),[])

    def test_only_missing_lead_subject_is_rejected(self):
        self.assertIn('lead_missing_subject',rejection_reasons(', còn có tên gọi khác.'))
        self.assertIn('lead_missing_subject',rejection_reasons('là một sinh vật trong truyện.'))
        self.assertEqual(rejection_reasons('Niên là một sinh vật.\n\nlà một phần của trích dẫn'),[])
        self.assertEqual(rejection_reasons('Là Một là tên một tác phẩm.'),[])

    def test_unicode_and_code_are_preserved_except_replacement_character(self):
        self.assertEqual(rejection_reasons('Tiếng Việt: Ắ, ệ; chữ 漢; hàm f() và cặp ().'),[])
        self.assertEqual(rejection_reasons('Một đoạn có ký tự \ufffd.'),['replacement_character'])
        self.assertIn('residual_caption_prefix',rejection_reasons('Bài viết.\nnhỏ|Một chú thích ảnh'))

    def test_incomplete_name_field_is_detected_without_guessing_the_name(self):
        self.assertIn('missing_named_object',rejection_reasons('Quận lỵ đóng ở'))
        self.assertIn('missing_named_object',rejection_reasons('Tên khai sinh là (6 tháng 6 năm 1829).'))
        self.assertEqual(rejection_reasons('Quận lỵ đóng ở Oshkosh. Tên khai sinh là An.'),[])


if __name__=='__main__':unittest.main()

import unittest
from data.fairytale_refinement import rejection


class FairyRefinementTests(unittest.TestCase):
    def test_page_numbers_inside_sentence(self):
        self.assertEqual(rejection('Vua rất 85 86 khen ngợi chàng trai.'), 'bare_number_run')

    def test_digits_in_rooster_call(self):
        self.assertEqual(rejection('Con gà gáy ò ó 0 0 trên hàng giậu.'), 'bare_number_run')

    def test_real_quantity_and_reduplication(self):
        self.assertIsNone(rejection('Ông cất 120 lạng bạc. Dòng nước trong trong như ngọc.'))

    def test_short_abbreviations_and_ellipsis(self):
        self.assertIsNone(rejection('Ông kể chuyện v.v... Rồi ông nhắc nơi khác, ở Tp.HCM.'))

    def test_unambiguous_function_duplicate(self):
        self.assertEqual(rejection('Chàng mang của của mình về nhà.'), 'repeated_function_word')

    def test_dense_missing_word_separators(self):
        self.assertEqual(rejection('Chàng đi,nhưng không thấy ai.Nàng gọi,mọi người đều quay lại.'), 'dense_spacing_errors')

    def test_format_control_is_not_silently_repaired(self):
        self.assertEqual(rejection('Người thợ\u200bbèn trở về.'), 'format_control')

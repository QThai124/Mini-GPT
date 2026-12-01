import unittest
from data.expanded_book_refinement import MULTITONE,reject_refined_window,reject_source_work


class RefinedBookTests(unittest.TestCase):
    def test_roman_and_written_chapters_but_not_normal_sentence(self):
        for text in ['CHƯƠNG IV - 29','Chương Bốn','chương 12']:
            self.assertEqual(reject_refined_window(text),'chapter_heading')
        self.assertIsNone(reject_refined_window('Đây là chương trình văn nghệ của lớp.'))

    def test_corrupt_word_and_dense_punctuation(self):
        self.assertEqual(reject_refined_window('đó 1à câu bị nhận dạng sai.'),'digit_letter_ocr')
        self.assertEqual(reject_refined_window('Cô hỏi,bà đáp,cô nghe,rồi đi.'),'merged_punctuation')
        self.assertIsNone(reject_refined_window('Cô hỏi, bà đáp. Họ cùng nghe rồi đi.'))

    def test_ocr_decision_requires_multiple_bad_windows(self):
        self.assertTrue(MULTITONE.search('rồị lờị'))
        self.assertFalse(MULTITONE.search('người thầy đứng giữa sân trường'))
        one=[(0,10,'rồị')]+[(0,10,'đã về')]*19
        self.assertIsNone(reject_source_work('Truyện Tác Giả',one)[0])
        self.assertEqual(reject_source_work('Truyện Tác Giả',one*3)[0],'frequent_ocr_corruption')

    def test_play_and_explicit_scene(self):
        self.assertEqual(reject_source_work('Tây Sương Ký Vương Thực Phủ',[])[0],'verse_or_play')
        self.assertEqual(reject_refined_window('Hai người nhấp nhô trên giường.'),'explicit_scene')
        self.assertIsNone(reject_refined_window('Những con sóng nhấp nhô ngoài khơi.'))


if __name__=='__main__':unittest.main()

import unittest
from data.prose_spacing import dense_spacing_errors, spacing_signals


class ProseSpacingTests(unittest.TestCase):
    def test_detects_repeated_missing_spaces_and_merged_vietnamese(self):
        self.assertTrue(dense_spacing_errors('Dân tộc;giúp bạn vàphát triển văn hóa,xây dựng tương lai.'))
        self.assertTrue(dense_spacing_errors('Công tác gồm công vận,nông vận,binh vận,phụ vận.'))

    def test_foreign_transliterations_and_numeric_separators_do_not_trigger(self):
        text='Trốtxkít và Ốtkít được đề cập trong bài. Giá 12,50; lúc 12:30. TP.HCM.'
        self.assertEqual(len(spacing_signals(text)['multi_tone_words']),2)
        self.assertFalse(dense_spacing_errors(text))

    def test_single_typo_and_correct_vietnamese_are_not_overfiltered(self):
        self.assertFalse(dense_spacing_errors('Học sinh đến trường,nhưng trời vẫn còn mưa.'))
        self.assertFalse(dense_spacing_errors('Văn hóa, giáo dục và thể thao giúp người dân cùng phát triển.'))


if __name__=='__main__':unittest.main()

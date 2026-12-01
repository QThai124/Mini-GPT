import unittest
from data.vnexpress_refinement import article_rejection


class VnExpressRefinementTests(unittest.TestCase):
    def test_promotional_bundle_is_an_article_exclusion(self):
        windows=[dict(text='Doanh nghiệp giới thiệu sản phẩm mới với công nghệ đột phá. '
                           'Khách hàng có thể đến showroom chính hãng để trải nghiệm.')]
        self.assertEqual(article_rejection('Ra mắt sản phẩm',windows),'promotional_language_density')

    def test_business_reporting_and_vietnamese_reduplication_remain(self):
        windows=[dict(text='Ngày ngày, anh làm việc ở công ty. Người người đi qua cửa hàng. '
                           'Doanh nghiệp này đang gặp khó khăn khi tìm khách hàng.')]
        self.assertIsNone(article_rejection('Câu chuyện của người lao động',windows))
        self.assertIsNone(article_rejection('Giải thưởng', [dict(text='Cô nhận giải thưởng cho bài văn.')]))

    def test_function_word_typo_and_hidden_control_are_rejected(self):
        self.assertEqual(article_rejection('Phỏng vấn',[dict(text='Anh muốn thương lượng hoặc hoặc tăng lương.')]),'repeated_function_word')
        self.assertEqual(article_rejection('Đi làm',[dict(text='Cô trở về\u200b nhà sau buổi làm việc.')]),'format_control_in_prose')


if __name__=='__main__':unittest.main()

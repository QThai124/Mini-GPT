import unittest
from data.fineweb_refinement import article_rejection, joined_vietnamese_word


class FinewebRefinementTests(unittest.TestCase):
    def test_accented_join_without_rejecting_foreign_brand_casing(self):
        self.assertEqual(joined_vietnamese_word('Anh nói tiếngThái rất tốt.'), 'tiếngThái')
        self.assertEqual(joined_vietnamese_word('Đến TháiLan để học.'), 'TháiLan')
        for text in ['Anh nói tiếng Thái rất tốt.', 'VietNamNet và VnExpress đưa tin.',
                     'Chiếc iPhone có YouTube và eBay.', 'McDonald đến thăm Chloé.']:
            self.assertIsNone(joined_vietnamese_word(text))

    def test_extra_repeat_is_rejected_without_rewriting_input(self):
        windows=[{'text':'Anh đi làm để để nuôi gia đình nhỏ.'}]
        self.assertEqual(article_rejection('',windows),'additional_repeated_function_word')
        self.assertEqual(windows[0]['text'],'Anh đi làm để để nuôi gia đình nhỏ.')
        self.assertIsNone(article_rejection('',[{'text':'Anh đi làm để nuôi gia đình nhỏ.'}]))
        self.assertIsNone(article_rejection('',[{'text':'Anh nghĩ về nhà, về những người thân.'}]))
        for text in ['Anh đi bộ từ từ để nhìn đường.',
                     'Loài cây này tồn tại tại nhiều khu vực.',
                     'Anh làm việc để để dành tiền mua nhà.',
                     'Cô quay về để để cái bát lên bàn.',
                     'Cho nên nên gọi điện trước khi đến.']:
            self.assertIsNone(article_rejection('',[{'text':text}]),text)

    def test_sponsor_mentions_alone_do_not_mean_promotion(self):
        promoted=[{'text':'Fanpage của chương trình có sự tài trợ vàng từ thương hiệu của nhà sản xuất.'}]
        self.assertEqual(article_rejection('',promoted),'sponsored_program_promotion')
        neutral=[{'text':'Thương hiệu này thông báo sẽ chấm dứt tài trợ cho đội bóng.'}]
        self.assertIsNone(article_rejection('',neutral))


if __name__=='__main__':unittest.main()

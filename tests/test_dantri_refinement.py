import unittest
from data.dantri_refinement import article_rejection


class DantriRefinementTests(unittest.TestCase):
    def reject(self,text):return article_rejection('Tin đời sống',[dict(text=text)])

    def test_damaged_glyphs_and_joined_titles_excluded_without_rewriting(self):
        self.assertEqual(self.reject('Điều đó hoàn toàn ɫhông thể hiện năng lực.'),'phonetic_or_modifier_letter_in_prose')
        self.assertEqual(self.reject('GSNguyễn chia sẻ về việc học.'),'joined_title_or_organization')
        self.assertIsNone(self.reject('GS Nguyễn chia sẻ về việc học tại TPHCM.'))
        self.assertIsNone(self.reject('René và José gặp nhau ở quán cà phê.'))
        self.assertIsNone(self.reject('Khách hàng đến TPBank để gửi tiền.'))

    def test_product_claims_excluded_but_ordinary_reporting_retained(self):
        self.assertEqual(self.reject('Cô tin chọn sản phẩm này cho cả nhà.'),'product_endorsement_copy')
        self.assertEqual(self.reject('Hãng giới thiệu công thức sản phẩm hợp khẩu vị.'),'advertorial_claim')
        self.assertEqual(self.reject('Sản phẩm tiên phong với công nghệ độc quyền, hiệu quả rõ rệt.'),'product_endorsement_copy')
        self.assertEqual(self.reject('Sản phẩm đã chinh phục người tiêu dùng.'),'product_endorsement_copy')
        self.assertIsNone(self.reject('Nhà máy thiếu nguyên liệu, công nhân lo sản phẩm không bán được.'))
        self.assertIsNone(self.reject('Cô ưu tiên lựa chọn chuyến tàu sớm để kịp về thăm mẹ.'))

    def test_existing_format_and_function_word_checks_remain(self):
        self.assertEqual(self.reject('Cô trở về\u200b nhà.'),'format_control_in_prose')
        self.assertEqual(self.reject('Các các bạn đi học.'),'repeated_function_word')

    def test_missing_sentence_boundaries_excluded_without_splitting(self):
        for text in ['Năm 2018.Chu Thanh trở về.', 'Cô về nhà.Trước đó cô đi học.', 'Hoa đẹp,giàn cây xanh.']:
            self.assertEqual(self.reject(text),'missing_sentence_or_clause_separator')
        self.assertIsNone(self.reject('GS.TS Nguyễn đến TPHCM. Khoảng cách là 3.5 km.'))

    def test_residual_photo_caption_and_article_repetition(self):
        self.assertEqual(self.reject('Trong ảnh là một căn phòng nhỏ.'),'residual_photo_caption')
        self.assertEqual(self.reject('Ngôi nhà bên đường (Ảnh chụp tháng hai).'),'residual_photo_caption')
        text='Cả gia đình cùng nhau dọn dẹp ngôi nhà để đón khách tới thăm. '
        self.assertEqual(self.reject(text+text),'repeated_article_phrases')

    def test_catalogues_excluded_but_natural_prose_allowed(self):
        self.assertEqual(self.reject('Khách hàng có thể chọn sản phẩm với màu sắc khác nhau.'),'product_customer_profile')
        self.assertEqual(self.reject('Điểm chuẩn tổ hợp A00, A01, C00 được công bố.'),'admission_score_listing')
        text='Địa điểm thứ nhất: Một ngôi làng yên bình.\nĐịa điểm thứ hai: Một khu phố nhỏ.\nĐịa điểm thứ ba: Một miền quê.'
        self.assertEqual(self.reject(text),'multiple_labelled_items')
        self.assertIsNone(self.reject('Mẹ nói: Con hãy giúp mẹ dọn nhà. Cả gia đình làm việc đến chiều.'))


if __name__=='__main__':unittest.main()

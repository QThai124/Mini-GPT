import unittest
from data.news_scale_quality import reject_scale_article, reject_scale_window


class NewsScaleQualityTests(unittest.TestCase):
    def setUp(self):
        self.text = ('Người mẹ chăm sóc khu vườn nhỏ, sau đó ngồi đọc sách bên cửa sổ. '
                     'Đứa trẻ kể lại những điều vừa học và hỏi mẹ về các loài cây trong vườn. '
                     'Hai mẹ con cùng tưới nước, nhặt lá khô rồi dọn dẹp những dụng cụ làm vườn.')

    def test_observed_advertorial_and_service_blocks(self):
        self.assertEqual(reject_scale_article('Bài báo', 'Chuyên mục Tư vấn pháp luật sẽ giải đáp thắc mắc.'), 'service_boilerplate')
        self.assertEqual(reject_scale_article('Chăm sóc', 'Kem dưỡng là lựa chọn lý tưởng cho những ai có quầng thâm.'), 'advertorial_claim')
        self.assertIsNone(reject_scale_article('Gia đình', self.text))
        self.assertEqual(reject_scale_article('Dịch vụ','Chỉ cần đăng ký dịch vụ là khách hàng có thể sử dụng.'),'advertorial_claim')
        self.assertEqual(reject_scale_article('Du lịch','Giải thưởng sẽ được trao cho những người tham gia đầu tiên.'),'reward_campaign_instructions')
        self.assertEqual(reject_scale_article('Nhà ở','Mức giá duplex - căn hộ hai tầng chỉ ngang với các dòng căn hộ khác.'),'property_sales_offer')
        self.assertIsNone(reject_scale_article('Đất đai','Nhà nước sẽ thu được khoản thuế lớn hơn từ đất đai. Chủ đầu tư phải chịu chi phí cao hơn.'))

    def test_merged_syllables_without_multiple_tone_marks(self):
        for word in ['antỉnh','xửtuyên']:
            self.assertEqual(reject_scale_window(self.text+' '+word+'.'),'ambiguous_merged_syllables')
        self.assertIsNotNone(reject_scale_window(self.text+' ngườivợ.'))
        # Adjacent vowel joins remain ambiguous to this shape check; it is not
        # a spelling dictionary or a claim that every merged word is removed.
        self.assertIsNone(reject_scale_window(self.text+' củaanh.'))
        self.assertEqual(reject_scale_window(self.text+'Tuy nhiên mọi người vẫn vui.'),'sentence_or_abbreviation_join')
        # Valid Vietnamese onsets, vowel clusters and codas must survive.
        from data.news_scale_quality import SYLLABLE
        import unicodedata
        from data.news_prose import TONES
        for word in ['nghiêng','giếng','gìn','quyền','quốc','người','hươu','ngoèo','khuya','huỵch','Đắk','thuyền','nguyễn','khuấy']:
            base=unicodedata.normalize('NFC',''.join(c for c in unicodedata.normalize('NFD',word.casefold()) if c not in TONES))
            self.assertIsNotNone(SYLLABLE.fullmatch(base),word)

    def test_incomplete_quotes_and_letter_digit_join_are_excluded(self):
        self.assertIsNone(reject_scale_window(self.text))
        self.assertIsNone(reject_scale_window('“'+self.text+'”'))
        self.assertIsNone(reject_scale_window('"'+self.text+'"'))
        for text in ['“'+self.text, self.text+'”', '"'+self.text, self.text+'"']:
            self.assertEqual(reject_scale_window(text), 'incomplete_double_quote')
        self.assertIsNotNone(reject_scale_window('”'+self.text+'“'))
        self.assertEqual(reject_scale_window(self.text.replace('đọc sách', 'xem2 ngày')), 'letter_digit_join')


if __name__ == '__main__': unittest.main()

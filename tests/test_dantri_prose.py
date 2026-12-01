import hashlib
import unittest
import unicodedata

from data.dantri_prose import canonical_article_url, extract_article, source_eligible, SOURCE_SPEC
from data.wiki_prose import normalize_source

PARAGRAPH = ('Buổi sáng, những người trong xóm cùng nhau quét dọn con đường nhỏ trước nhà. '
             'Sau khi làm xong, họ ngồi dưới bóng cây trò chuyện và uống nước cùng nhau. '
             'Bọn trẻ vui vẻ nhặt những chiếc lá cuối cùng rồi mang vào thùng rác bên cạnh cổng. ')
SECOND = ('Chiều hôm đó, các gia đình lại ra vườn tưới cây và chăm sóc luống rau xanh. '
          'Người lớn chỉ cho các em nhỏ cách giữ đất ẩm để cây mau bén rễ. '
          'Mọi người chia nhau dụng cụ, cùng làm việc đến khi mặt trời xuống phía sau ngọn đồi. ')


class DantriProseTests(unittest.TestCase):
    def test_pinned_source_and_category(self):
        row = dict(source=SOURCE_SPEC['repository'], source_revision=SOURCE_SPEC['revision'],
                   source_subset='dantri', title='Một ngày trong xóm',
                   url='https://dantri.com.vn/doi-song/mot-ngay-12345.htm')
        self.assertTrue(source_eligible(row))
        for change in [dict(source_revision='main'), dict(source_subset='vnexpress'),
                       dict(url='https://dantri.com.vn/kinh-doanh/mot-ngay-12345.htm')]:
            self.assertFalse(source_eligible({**row, **change}))

    def test_reject_ambiguous_urls(self):
        path='dantri.com.vn/doi-song/mot-ngay-12345.htm'
        for url in ['http://'+path, 'https://user@'+path, 'https://'+path+'?x=1',
                    'https://'+path+'#part', 'https://dantri.com.vn.evil.test/a-1.htm',
                    'https://dantri.com.vn:443/doi-song/a-1.htm', None]:
            self.assertIsNone(canonical_article_url(url))
        self.assertEqual(canonical_article_url('https://www.'+path), 'https://'+path)

    def test_normalization_exact_spans(self):
        raw=unicodedata.normalize('NFD', (PARAGRAPH+SECOND)+'\n'+SECOND+PARAGRAPH)
        source=normalize_source(raw); windows, _, digest=extract_article(raw)
        self.assertTrue(windows)
        self.assertEqual(digest, hashlib.sha256(source.encode()).hexdigest())
        for row in windows:
            a,b=row['source_span'];self.assertEqual(source[a:b],row['text'])

    def test_rejected_caption_is_barrier(self):
        a=PARAGRAPH+SECOND;b=SECOND+PARAGRAPH
        raw=a+'\n'+PARAGRAPH+' (Ảnh: Tác giả).\n'+b
        rows,counts,_=extract_article(raw)
        self.assertEqual(counts['caption_or_credit'],1)
        self.assertEqual([r['text'] for r in rows],[a.strip(),b.strip()])

    def test_service_tail_stops_even_if_later_prose_is_valid(self):
        body=(PARAGRAPH+SECOND).strip()+'\n'+(SECOND+PARAGRAPH).strip()
        raw=body+'\nMọi sự giúp đỡ xin gửi về quỹ.\n'+SECOND+PARAGRAPH
        rows,counts,_=extract_article(raw)
        self.assertEqual(counts['terminal_service_block'],1)
        self.assertEqual([r['text'] for r in rows],[body.strip()])

    def test_advertisement_excludes_entire_article(self):
        rows,counts,_=extract_article(PARAGRAPH+SECOND, 'Chương trình khuyến mại mới')
        self.assertFalse(rows);self.assertEqual(counts,{'promotional_article':1})

    def test_contact_and_open_quote_are_barriers(self):
        good=PARAGRAPH+SECOND
        for bad,reason in [(PARAGRAPH+' Số tài khoản của quỹ ở bên dưới.', 'contact_or_link'),
                           ('“'+PARAGRAPH,'incomplete_double_quote')]:
            rows,counts,_=extract_article(good+'\n'+bad+'\n'+good)
            self.assertEqual(counts[reason],1)
            self.assertEqual(len(rows),2)


if __name__ == '__main__':
    unittest.main()

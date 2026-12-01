import hashlib
import unittest
from data.fineweb_news import article_identity,source_eligible,RAW_FILES,REPOSITORY,REVISION,news_line_rejection,extract_article
from data.wiki_prose import line_rejection,normalize_source,prose_windows


class FinewebNewsTests(unittest.TestCase):
    def test_observed_legacy_and_current_articles(self):
        urls=['http://vnexpress.net/tin-tuc/tam-su/nguoi-ban-cu-1234567.html',
              'http://giadinh.vnexpress.net/tin-tuc/to-am/nguoi-ban-cu-1234567.html',
              'http://tuoitre.vn/Chinh-tri-Xa-hoi/500484/Hon-15000-nguoi-dang-ky-hien-xac.html',
              'http://tuoitre.vn/tin/20170224/cau-chuyen-moi/1269949.html',
              'https://tuoitre.vn/cau-chuyen-moi-20201202103455678.htm',
              'http://vtc.vn/1-344313/kinh-te/cau-chuyen-moi.htm',
              'https://vtc.vn/cau-chuyen-moi-ar345678.html',
              'http://vietnamnet.vn/vn/xa-hoi/65990/cau-chuyen-moi.html',
              'https://m.vietnamnet.vn/vn/doi-song/cau-chuyen-moi-123456.html',
              'http://thanhnien.vn/doi-song/cau-chuyen-moi-123456.html',
              'https://dantri.com.vn/doi-song/cau-chuyen-moi-123456.htm']
        for url in urls:
            with self.subTest(url=url):self.assertIsNotNone(article_identity(url))
        self.assertEqual(article_identity(urls[8])['canonical_url'],'https://vietnamnet.vn/vn/doi-song/cau-chuyen-moi-123456.html')

    def test_rejects_non_article_hosts_and_unsafe_urls(self):
        urls=['https://shop.vnexpress.net/foo-123.html','https://raovat.vnexpress.net/foo-123.html',
              'https://pay.vtc.vn/foo-ar123.html','https://vnexpress.net.evil.example/foo-123.html',
              'https://vnexpress.net@evil.example/foo-123.html','https://user@vnexpress.net/foo-123.html',
              'https://vnexpress.net:443/foo-123.html','https://vnexpress.net/foo-123.html?q=1',
              'https://vnexpress.net/foo-123.html#x','https://vnexpress.net/photo/foo-123.html',
              'https://vnexpress.net/tag/foo-123.html','https://vnexpress.net/%2e%2e/foo-123.html',
              'http://vnexpress.net/trung-quoc/tag-245963-1.html',
              'https://vnexpress.net/doi-song','https://vnexpress.net:broken/foo-123.html','',None]
        for url in urls:
            with self.subTest(url=url):self.assertIsNone(article_identity(url))

    def test_pinned_training_source_only(self):
        name,digest=next(iter(RAW_FILES.items()))
        row=dict(source=REPOSITORY,source_revision=REVISION,source_config='vie_Latn',source_split='train',
                 source_file=name,source_file_sha256=digest,language='vie',language_script='Latn',language_score=.99,
                 url='https://vnexpress.net/cau-chuyen-moi-123456.html')
        self.assertTrue(source_eligible(row))
        for key,value in [('source_split','test'),('source_revision','main'),('source_file_sha256','0'*64),
                          ('language','eng'),('language_score',.5),('source_file','data/vie_Latn/train/999.parquet')]:
            with self.subTest(key=key):self.assertFalse(source_eligible({**row,key:value}))

    def test_short_complete_prose_not_headings_or_credits(self):
        for line in ['Mẹ vội đưa con về nhà.','Cô bé đứng bên cửa sổ.','Tôi trở lại căn nhà cũ.']:
            self.assertEqual(line_rejection(line),'short_or_heading')
            self.assertIsNone(news_line_rejection(line))
        for line in ['Một buổi chiều yên tĩnh','Nguyễn Thị Thu Hà.','Ảnh: Mẹ cùng con về nhà.',
                     'Theo thông tin từ báo.','2024 2025 2026 2027.','Cô nói:','Mẹ đưa <bos> về nhà.']:
            self.assertIsNotNone(news_line_rejection(line))

    def test_contiguous_short_lines_and_hard_barrier(self):
        left=('Buổi chiều, Lan trở về căn nhà nhỏ và nhìn thấy mẹ đang chuẩn bị bữa tối cho mọi người. '
              'Cô đặt chiếc túi lên bàn rồi nhẹ nhàng kể lại những chuyện đã xảy ra trong ngày hôm đó.')
        right=('Ngoài sân, những tán cây khẽ lay động trong gió và vài đứa trẻ đang cùng nhau chơi đùa. '
               'Lan mở cửa sổ để đón ánh sáng, còn mẹ tiếp tục xếp bát đũa và chờ những người thân trở về.')
        raw=left+'\nMẹ vội đưa con về nhà.\n'+right
        strict=extract_article(raw)[0];joined=extract_article(raw,keep_short=True)[0]
        self.assertEqual(strict,[])
        self.assertEqual(len(joined),1)
        self.assertEqual(joined[0]['text'],normalize_source(raw))
        self.assertEqual(joined[0]['text'],normalize_source(raw)[slice(*joined[0]['source_span'])])
        bad=left+'\nẢnh: Mẹ cùng con về nhà.\n'+right
        self.assertEqual(extract_article(bad,keep_short=True)[0],[])
        self.assertEqual(prose_windows(raw),prose_windows(raw,paragraph_rejection=line_rejection))

    def test_hash_covers_full_source_even_when_tail_is_removed(self):
        raw='Mẹ vội đưa con về nhà.\nĐọc thêm những bài viết khác tại đây.\nMột đoạn cuối.'
        windows,counts,digest=extract_article(raw,keep_short=True)
        self.assertEqual(digest,hashlib.sha256(normalize_source(raw).encode()).hexdigest())
        self.assertEqual(counts['terminal_service_block'],1)
        self.assertEqual(windows,[])
        # Source normalization happens exactly once when computing its identity.
        trailing=raw+'\n\n\n'
        self.assertEqual(extract_article(trailing)[2],hashlib.sha256(normalize_source(trailing).encode()).hexdigest())


if __name__=='__main__':unittest.main()

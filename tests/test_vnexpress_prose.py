import unittest,unicodedata
from data.vnexpress_prose import canonical_article_url,extract_article,source_eligible,REPOSITORY,REVISION,SUBSET
from data.wiki_prose import normalize_source

P=('Người mẹ cùng con trai chuẩn bị hành lý cho chuyến đi vào sáng hôm sau. '
   'Họ mang theo quần áo, thức ăn và những vật dụng cần thiết để cùng khám phá các miền quê. ')
Q=('Khi đến nơi, hai mẹ con cùng đi dạo trên con đường nhỏ cạnh dòng sông. '
   'Người con chụp lại những bức ảnh đẹp và trò chuyện với người dân về cuộc sống ở vùng đất này. ')
R=('Sau hành trình dài, cả gia đình trở về ngôi nhà quen thuộc với rất nhiều kỷ niệm. '
   'Những bức ảnh được cất giữ cẩn thận trong cuốn sổ để mọi người cùng xem lại vào cuối tuần. ')


class VnExpressProseTests(unittest.TestCase):
    def test_article_urls_and_scope_exclude_video_and_unpinned_sources(self):
        url='https://vnexpress.net/cau-chuyen-gia-dinh-12345.html'
        self.assertEqual(canonical_article_url(url),url)
        for bad in [url+'?x=1',url+'#a',url.replace('vnexpress.net','video.vnexpress.net'),
                    url.replace('https://','http://'),url.replace('https://','https://a@'),
                    'https://vnexpress.net/topic/test',None]:self.assertIsNone(canonical_article_url(bad))
        row=dict(source=REPOSITORY,source_revision=REVISION,source_subset=SUBSET,title='Gia đình',url=url)
        self.assertTrue(source_eligible(row))
        self.assertFalse(source_eligible(dict(row,source_revision='main')))

    def test_nfd_boilerplate_and_caption_boundaries_preserve_exact_source(self):
        # Valid prose before/after a long caption must remain separate.
        left=(P+Q+R).strip();right=(R+P+Q).strip()
        caption=P+'Ảnh: Tác giả.'
        raw=unicodedata.normalize('NFD','Hope\nEnd Hope\n'+left+'\n'+caption+'\n'+right+'\nTên tác giả')
        windows,counts,_=extract_article(raw);source=normalize_source(raw)
        self.assertEqual([w['text'] for w in windows],[left,right])
        self.assertEqual(counts['caption_or_credit'],1)
        for row in windows:self.assertEqual(source[slice(*row['source_span'])],row['text'])

    def test_short_video_and_promotional_copy_are_rejected(self):
        self.assertEqual(extract_article('Hope\nEnd Hope\nMột đoạn video ngắn.')[0],[])
        windows,counts,_=extract_article(P+Q+R+' Chính sách bảo hành dành cho người mua.')
        self.assertEqual(windows,[]);self.assertEqual(counts,{'promotional_article':1})


if __name__=='__main__':unittest.main()

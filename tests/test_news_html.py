import base64,gzip,hashlib,unittest
from data.news_html import verified_html,body_paragraphs,extract_html_aligned

P=('Buổi chiều, Lan trở về căn nhà nhỏ và nhìn thấy mẹ đang chuẩn bị bữa tối cho mọi người. '
   'Cô đặt chiếc túi lên bàn rồi nhẹ nhàng kể lại những chuyện đã xảy ra trong ngày hôm đó.')
Q=('Ngoài sân, những tán cây khẽ lay động trong gió và vài đứa trẻ đang cùng nhau chơi đùa. '
   'Lan mở cửa sổ để đón ánh sáng, còn mẹ tiếp tục xếp bát đũa và chờ những người thân trở về.')


class NewsHtmlTests(unittest.TestCase):
    def test_explicit_leading_location_is_metadata_not_a_glued_word(self):
        lead='Tiền đạo tìm cơ hội thi đấu ở một đội bóng mới.'
        page=('<article class="fck_detail"><p class="description">\n'
              '<span class="location-stamp">Đức</span>'+lead+'</p><p>'+P+'</p></article>')
        self.assertEqual(body_paragraphs(page,'vnexpress.net'),([lead,P],['Đức'+lead]))
        inline=page.replace('<span class="location-stamp">Đức</span>'+lead,
                            'Anh đến <span class="location-stamp">Đức</span> để thi đấu.')
        good,bad=body_paragraphs(inline,'vnexpress.net')
        self.assertEqual(good,[P]);self.assertIn('Anh đến Đức để thi đấu.',bad)
        normal='<article class="fck_detail"><p>Nước <b>Đức</b> có nhiều đội bóng.</p></article>'
        self.assertEqual(body_paragraphs(normal,'vnexpress.net'),(['Nước Đức có nhiều đội bóng.'],[]))

    def test_explicit_advertising_box_does_not_become_article_body(self):
        # An observed VnExpress box is inside fck_detail; ancestry, not brand
        # words, identifies it. A normal article mention remains eligible.
        normal='Bài viết phân tích quảng cáo và nhắc đến FUNiX trong nội dung chính.'
        page=('<article class="fck_detail"><p>'+P+'</p><div class="box_quangcao list_news">'
              '<div><p>'+Q+'</p></div></div><p>'+normal+'</p></article>')
        self.assertEqual(body_paragraphs(page,'vnexpress.net'),([P,normal],[Q]))

    def test_verified_capture_and_historical_encoding_header(self):
        expected=dict(id='<urn:uuid:test>',url='https://vnexpress.net/story-123.html',date='2015-09-04T23:10:11Z')
        def digest(b):return 'sha1:'+base64.b32encode(hashlib.sha1(b).digest()).decode()
        for compressed in [False,True]:
            html=b'<html><p>Hello.</p></html>';payload=gzip.compress(html) if compressed else html
            block=b'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n'+payload
            head=('WARC/1.0\r\nWARC-Type: response\r\nWARC-Record-ID: '+expected['id']+
                  '\r\nWARC-Target-URI: '+expected['url']+'\r\nWARC-Date: '+expected['date']+
                  '\r\nContent-Length: '+str(len(block))+'\r\nWARC-Block-Digest: '+digest(block)+
                  '\r\nWARC-Payload-Digest: '+digest(payload)+'\r\n\r\n').encode()
            capture=gzip.compress(head+block+b'\r\n\r\n')
            result,proof=verified_html(capture,expected)
            self.assertEqual(result,html.decode());self.assertEqual(proof['stored_payload_gzip'],compressed)
            with self.assertRaisesRegex(ValueError,'identity'):verified_html(capture,dict(expected,id='other'))
            damaged=block[:-1]+bytes([block[-1]^1])
            with self.assertRaisesRegex(ValueError,'digest'):verified_html(gzip.compress(head+damaged),expected)
            with self.assertRaisesRegex(ValueError,'size limit'):verified_html(capture,expected,max_bytes=10)

    def test_body_only_excludes_caption_related_and_author(self):
        page=('<div id="ArticleContent"><p>'+P+'</p><table><tr><td class="image_desc"><p>Ảnh gia đình.</p></td></tr></table>'
              '<p>Mẹ vội đưa con về nhà.</p><div class="inner-article"><p>Một bài khác đã xảy ra ở nơi khác.</p></div>'
              '<p>'+Q+'</p><p style="text-align: right">Nguyễn Văn An.</p></div><p>Footer outside.</p>')
        good,bad=body_paragraphs(page,'vietnamnet.vn')
        self.assertEqual(good,[P,'Mẹ vội đưa con về nhà.',Q])
        self.assertEqual(len(bad),3)
        with self.assertRaisesRegex(ValueError,'layout'):body_paragraphs(page,'unknown')
        with self.assertRaisesRegex(ValueError,'layout'):body_paragraphs(page+page,'vietnamnet.vn')

    def test_alignment_keeps_short_prose_but_never_bridges_foreign_text(self):
        source=P+'\nMẹ vội đưa con về nhà.\n'+Q
        page='<div class="fck_detail">'+''.join('<p>'+s+'</p>' for s in source.split('\n'))+'</div>'
        windows,_,_=extract_html_aligned(source,page,'vnexpress.net')
        self.assertEqual([w['text'] for w in windows],[source])
        polluted=P+'\nMẹ vội đưa con về nhà.\nMột câu giới thiệu khác xen vào bài.\n'+Q
        self.assertEqual(extract_html_aligned(polluted,page,'vnexpress.net')[0],[])
        for window in windows:self.assertEqual(source[slice(*window['source_span'])],window['text'])

    def test_source_order_or_repeated_body_is_not_guessed(self):
        page='<div id="ArticleContent"><p>'+P+'</p><p>'+Q+'</p></div>'
        with self.assertRaisesRegex(ValueError,'order'):extract_html_aligned(Q+'\n'+P,page,'vietnamnet.vn')
        self.assertEqual(body_paragraphs('<div id="ArticleContent"><p>'+P+'<p>'+Q+'</div>','vietnamnet.vn')[0],[P,Q])
        duplicate='<div id="ArticleContent"><p>'+P+'</p><p>'+P+'</p></div>'
        self.assertEqual(extract_html_aligned(P,duplicate,'vietnamnet.vn')[0],[])

    def test_length_ablation_keeps_source_and_rejection_barriers(self):
        # Each long paragraph can stand alone; removing the connecting sentence
        # must split the run, not concatenate the surrounding paragraphs.
        left=P+' '+Q
        right=(Q+' '+P).replace('Lan','Mai')
        short='Mẹ vội đưa con về nhà.'
        source='\n'.join([left,short,right])
        page='<article class="fck_detail">'+''.join('<p>'+s+'</p>' for s in source.split('\n'))+'</article>'
        relaxed,_,a=extract_html_aligned(source,page,'vnexpress.net')
        strict,reasons,b=extract_html_aligned(source,page,'vnexpress.net',keep_short=False)
        self.assertEqual([w['text'] for w in relaxed],[source])
        self.assertEqual([w['text'] for w in strict],[left,right])
        self.assertEqual(a,b);self.assertEqual(reasons['short_or_heading'],1)
        for row in strict+relaxed:self.assertEqual(source[slice(*row['source_span'])],row['text'])
        # Caption exclusion remains effective in both arms, regardless of length.
        caption_page=page.replace('<p>'+short+'</p>','<p class="caption">'+short+'</p>')
        for keep in [True,False]:
            self.assertEqual([w['text'] for w in extract_html_aligned(source,caption_page,'vnexpress.net',keep_short=keep)[0]],[left,right])
        with self.assertRaisesRegex(ValueError,'boolean'):
            extract_html_aligned(source,page,'vnexpress.net',keep_short=1)

    def test_br_segments_are_distinct_from_html_formatting_whitespace(self):
        page='<article class="fck_detail"><p>\n'+P+'<br><br>'+Q+'</p><p class="Image">Một chú thích ảnh.</p></article>'
        good,bad=body_paragraphs(page,'vnexpress.net')
        self.assertEqual(good,[P,Q]);self.assertEqual(bad,['Một chú thích ảnh.'])
        self.assertEqual(extract_html_aligned(P+'\n'+Q,page,'vnexpress.net')[0][0]['text'],P+'\n'+Q)
        page='<article class="fck_detail"><p>Mẹ vội\n đưa con về nhà.</p></article>'
        self.assertEqual(body_paragraphs(page,'vnexpress.net')[0],['Mẹ vội đưa con về nhà.'])

    def test_nested_mobile_and_modern_roots_but_not_sibling_bodies(self):
        page='<div id="Article-Content"><vnn><div id="Article-Content"><p>'+P+'</p></div></vnn></div>'
        self.assertEqual(body_paragraphs(page,'vietnamnet.vn')[0],[P])
        page='<div id="maincontent" class="maincontent HiddenDescription"><p>'+P+'</p><div class="inner-article"><p>'+Q+'</p></div></div>'
        self.assertEqual(body_paragraphs(page,'vietnamnet.vn'),([P],[Q]))


if __name__=='__main__':unittest.main()

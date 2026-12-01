import hashlib
import unittest
from unittest.mock import patch
from data.newspaper_narrative import extract_narrative_article
from data.news_html import body_paragraphs

URL='https://vnexpress.net/ky-su-1234567.html'
PROSE=['Một buổi sáng, tôi mở cửa nhìn ra sân.', 'Mẹ đã chờ tôi bên gốc cây từ sớm.', 'Chúng tôi cùng lên đường.']

def page():
    return ('<link rel="canonical" href="'+URL+'">'
        '<meta name="tt_article_id" content="1234567"><meta name="tt_category_id" content="1004935">'
        '<meta name="pubdate" content="2026-11-20T08:00:00+07:00">'
        '<ul class="breadcrumb"><li><a href="/goc-nhin/van-hoa-loi-song">Văn hóa &amp; lối sống</a></li></ul>'
        '<article class="fck_detail"><h1 class="title-detail">Ký sự</h1>'
        '<div class="info-detail-tg flexbox" data-campaign="Box-TacGia"><h3>Tác giả A</h3>'
        '<p class="description">Tác giả sách</p></div>'
        '<p class="description">'+PROSE[0]+'</p><p class="Normal">'+PROSE[1]+'</p>'
        '<figure class="tplCaption"><p class="Image">Ảnh minh họa</p></figure>'
        '<p class="Normal">'+PROSE[2]+'</p><p align="right" class="Normal">Tác giả A</p>'
        '<span id="article-end"></span></article>')

def extract(html):return extract_narrative_article(html,URL,'opinion_culture','Ký sự')

def video():
    return ('<figure class="item_slide_show clearfix">'
        '<div class="box_embed_video_parent" id="video_parent_123" data-vid="123" data-articleoriginal="1234567">'
        '<div><video id="media-video-123"></video><div class="parser_title">Tiêu đề video</div></div>'
        '</div><figcaption class="desc_cation"><div class="inner_caption">'
        '<p class="Image">Chú thích <em>video</em>.</p></div></figcaption></figure>')

class NewspaperNarrativeTests(unittest.TestCase):
    def test_author_card_and_legacy_byline_are_not_narrative_but_lead_is(self):
        record=extract(page())
        self.assertEqual(record['paragraphs'],PROSE)
        self.assertFalse(record['accepted_for_training'])
        self.assertIn('Tác giả sách',record['excluded_paragraphs'])
        self.assertIn('Tác giả A',record['excluded_paragraphs'])
        for span,text in zip(record['paragraph_spans'],PROSE):
            self.assertEqual(record['text'][slice(*span)],text)
        # The same phrase in real prose must not be removed by a keyword rule.
        self.assertEqual(extract(page().replace(PROSE[1],'Tác giả sách'))['paragraphs'][1],'Tác giả sách')
        # A generic div with the same words does not count as a verified card.
        changed=page().replace('data-campaign="Box-TacGia"','data-campaign="SomethingElse"')
        self.assertIn('Tác giả sách',body_paragraphs(changed,'vnexpress.net')[0])
        with self.assertRaises(ValueError):extract(changed)

    def test_unknown_blocks_and_bare_text_cannot_disappear_between_paragraphs(self):
        for addition in ['<h2>Một bước ngoặt</h2>','<div>Chuyện tiếp theo.</div>',
                         '<blockquote>Lời quan trọng.</blockquote>','Một dòng bị mất.']:
            with self.subTest(addition=addition),self.assertRaises(ValueError):
                extract(page().replace('<p class="Normal">'+PROSE[1],addition+'<p class="Normal">'+PROSE[1]))

    def test_single_centered_media_figure_does_not_allow_unaccounted_prose(self):
        media='<div style="text-align:center"><figure class="item_slide_show clearfix"><p>Chú thích video.</p></figure></div>'
        position='<p class="Normal">'+PROSE[1]
        self.assertEqual(extract(page().replace(position,media+position))['paragraphs'],PROSE)
        for extra in ['Văn bản quan trọng.','<p>Văn bản quan trọng.</p>']:
            mixed=media.replace('</div>',extra+'</div>')
            with self.assertRaises(ValueError):extract(page().replace(position,mixed+position))

    def test_source_identity_is_checked_independently_of_body(self):
        for old,new in [('content="1234567"','content="1234568"'),('content="1004935"','content="1003819"'),
                        ('href="/goc-nhin/van-hoa-loi-song"','href="/tam-su"'),
                        ('2026-11-20T08:00:00+07:00','2026-11-20T08:00:00')]:
            with self.subTest(old=old),self.assertRaises(ValueError):extract(page().replace(old,new))
        with self.assertRaises(ValueError):extract(page()+'<meta name="tt_article_id" content="1234567">')
        with self.assertRaises(ValueError):extract_narrative_article(page(),URL,'journey')
        with self.assertRaises(ValueError):extract_narrative_article(page(),URL,'opinion_culture','Tên khác')

    def test_direct_video_layout_keeps_caption_out_and_story_in(self):
        position='<p class="Normal">'+PROSE[1]
        result=extract(page().replace(position,video()+position))
        self.assertEqual(result['paragraphs'],PROSE)
        self.assertIn('Chú thích video.',result['excluded_paragraphs'])
        for changed in [video().replace('data-articleoriginal="1234567"','data-articleoriginal="7654321"'),
                        video().replace('media-video-123','media-video-124'),
                        video().replace('</figure>','<p>Đoạn kể cần giữ.</p></figure>'),
                        video().replace('<video','<div>Đoạn kể cần giữ.</div><video'),
                        video().replace('class="Image"','class="Normal"')]:
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                extract(page().replace(position,changed+position))

    def test_centered_video_with_normal_prose_preserves_source_order(self):
        paragraph='<p class="Normal">'+PROSE[1]+'</p>'
        wrapper='<div style="text-align:center">'+video()+paragraph+'</div>'
        result=extract(page().replace(paragraph,wrapper))
        self.assertEqual(result['paragraphs'],PROSE)
        for span,text in zip(result['paragraph_spans'],PROSE):
            self.assertEqual(result['text'][slice(*span)],text)
        for addition in ['Chữ ngoài đoạn.','<div>Đoạn kể cần giữ.</div>','<h2>Tiêu đề giữa bài.</h2>']:
            with self.subTest(addition=addition),self.assertRaises(ValueError):
                extract(page().replace(paragraph,wrapper.replace(paragraph,addition+paragraph)))

    def test_legacy_opinion_requires_its_own_primary_category_and_breadcrumb(self):
        html=page().replace('content="1004935"','content="1003450"').replace(
            'href="/goc-nhin/van-hoa-loi-song">Văn hóa &amp; lối sống','href="/goc-nhin">Góc nhìn')
        self.assertEqual(extract_narrative_article(html,URL,'opinion_legacy')['paragraphs'],PROSE)
        with self.assertRaises(ValueError):extract_narrative_article(html,URL,'opinion_culture')
        with self.assertRaises(ValueError):extract_narrative_article(page(),URL,'opinion_legacy')

    def test_reviewed_appeal_must_be_exact_and_at_the_end(self):
        tail='Thông tin ủng hộ chương trình.'
        box='<div class="box_brief_info"><p>'+tail+'</p></div>'
        widget='<div data-component-type="quy_hy_vong"><ul><li>Mã chương trình</li></ul></div>'
        allowed=frozenset({hashlib.sha256(tail.encode('utf8')).hexdigest()})
        at_end=page().replace('<p align="right"',box+widget+'<p align="right"')
        with self.assertRaisesRegex(ValueError,'Unreviewed'):extract(at_end)
        with patch('data.newspaper_narrative.REVIEWED_APPEAL_SHA256',allowed):
            result=extract(at_end)
            self.assertEqual(result['paragraphs'],PROSE)
            self.assertTrue(result['reviewed_appeal_removed'])
            with self.assertRaisesRegex(ValueError,'interrupts'):
                extract(page().replace('<p class="Normal">'+PROSE[1],box+'<p class="Normal">'+PROSE[1]))
            with self.assertRaisesRegex(ValueError,'lacks'):
                extract(page().replace('<p align="right"',widget+'<p align="right"'))
            with self.assertRaisesRegex(ValueError,'interrupts'):
                extract(page().replace('<p align="right"',widget+box+'<p align="right"'))

    def test_lead_order_ambiguity_and_exact_duplicate(self):
        lead='<p class="description">'+PROSE[0]+'</p>'
        for html in [page().replace(lead,lead+lead),page().replace(lead,'').replace('</article>',lead+'</article>')]:
            with self.assertRaises(ValueError):extract(html)
        duplicate=page().replace(lead,lead+'<p class="Normal">'+PROSE[0]+'</p>')
        self.assertEqual(extract(duplicate)['paragraphs'],PROSE)
        self.assertEqual(extract(duplicate)['lead_disposition'],'exact_body_duplicate_removed')

if __name__=='__main__':unittest.main()

import unittest
from data.reader_news import extract_reader_article, PUBLISHER_CONTACT_TAILS
from data.news_html import body_paragraphs


URL = 'https://vnexpress.net/chuyen-gia-dinh-1234567.html'
BODY = ['Tôi đi làm về và thấy mẹ đang ngồi trong bếp.',
        'Mẹ đưa cho tôi một bát canh còn nóng.',
        'Tôi cảm ơn mẹ rồi ngồi xuống bàn ăn.']


def page():
    return ('<link rel="canonical" href="' + URL + '">'
            '<meta name="tt_article_id" content="1234567">'
            '<meta name="tt_category_id" content="1001014">'
            '<meta name="pubdate" content="2020-02-25T02:00:00+07:00">'
            '<ul class="breadcrumb"><li><a href="/tam-su">Tâm sự</a></li></ul>'
            '<h1 class="title-detail">Chuyện gia đình</h1>'
            '<article class="fck_detail"><p class="description">' + BODY[1] + '</p>'
            + ''.join('<p class="Normal">' + p + '</p>' for p in BODY)
            + '<figure><p class="Image">Minh họa AI</p></figure>'
              '<p style="text-align: right">Một độc giả</p></article>')


class ReaderNewsTests(unittest.TestCase):
    def test_preserves_body_order_without_duplicate_lead_caption_or_credit(self):
        record = extract_reader_article(page(), URL, 'Chuyện gia đình')
        self.assertEqual(record['paragraphs'], BODY)
        self.assertFalse(record['accepted_for_training'])
        for span, paragraph in zip(record['paragraph_spans'], BODY):
            self.assertEqual(record['text'][slice(*span)], paragraph)
        self.assertIn(BODY[1], record['excluded_paragraphs'])
        self.assertIn('Minh họa AI', record['excluded_paragraphs'])
        # Existing extraction retains its previous default behavior.
        self.assertEqual(body_paragraphs(page(), 'vnexpress.net')[0], [BODY[1]] + BODY)

    def test_unique_lead_preserves_introduction_and_exact_source_order(self):
        intro='Tôi quen em từ năm ngoái. Em đang sống cùng mẹ ở Hà Nội.'
        html=page().replace('<p class="description">'+BODY[1],'<p class="description">'+intro)
        record=extract_reader_article(html,URL)
        self.assertEqual(record['paragraphs'],[intro]+BODY)
        self.assertEqual(record['lead']['disposition'],'preserved_in_source_order')
        self.assertNotIn(intro,record['excluded_paragraphs'])
        self.assertEqual(record['text'],'\n'.join([intro]+BODY))
        for span,paragraph in zip(record['paragraph_spans'],record['paragraphs']):
            self.assertEqual(record['text'][slice(*span)],paragraph)

    def test_lead_must_be_unambiguous_and_in_its_original_opening_position(self):
        lead='<p class="description">'+BODY[1]+'</p>'
        for html in (page().replace(lead,lead+lead),
                     page().replace(lead,'').replace('</article>',lead+'</article>'),
                     page().replace(lead,'')+lead):
            with self.subTest(html=html), self.assertRaisesRegex(ValueError,'[Ll]ead'):
                extract_reader_article(html,URL)
        no_lead=extract_reader_article(page().replace(lead,''),URL)
        self.assertEqual(no_lead['paragraphs'],BODY)
        self.assertEqual(no_lead['lead']['disposition'],'absent')

    def test_rejects_wrong_source_identity_section_title_and_date(self):
        for old, new in [('<meta name="tt_article_id" content="1234567">', '<meta name="tt_article_id" content="1234568">'),
                         ('content="1001014"', 'content="1001000"'),
                         ('href="/tam-su"', 'href="/kinh-doanh"'),
                         ('2020-02-25T02:00:00+07:00', '2020-02-25T02:00:00')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                extract_reader_article(page().replace(old, new), URL)
        with self.assertRaises(ValueError): extract_reader_article(page(), URL, 'Tên khác')
        with self.assertRaises(ValueError): extract_reader_article(page(), URL + '?x=1')
        with self.assertRaises(ValueError):
            extract_reader_article(page().replace('rel="canonical" href="https://vnexpress.net',
                                                  'rel="canonical" href="https://example.org'), URL)

    def test_ambiguous_metadata_and_body_are_not_guessed(self):
        for suffix in ['<meta name="tt_category_id" content="1001014">',
                       '<article class="fck_detail"><p>Thân bài khác.</p></article>']:
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                extract_reader_article(page() + suffix, URL)
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            extract_reader_article(page().replace(BODY[2], BODY[0]), URL)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            body_paragraphs(page(), 'vnexpress.net', include_description=0)

    def test_observed_publisher_footer_is_removed_only_at_the_tail(self):
        for footer in sorted(PUBLISHER_CONTACT_TAILS):
            with self.subTest(footer=footer):
                at_tail = page().replace('</article>', '<p class="Normal">' + footer + '</p></article>')
                result = extract_reader_article(at_tail, URL)
                self.assertEqual(result['paragraphs'], BODY)
                self.assertIn(footer, result['excluded_paragraphs'])
                in_middle = page().replace('<p class="Normal">' + BODY[1],
                                           '<p class="Normal">' + footer + '</p><p class="Normal">' + BODY[1])
                with self.assertRaisesRegex(ValueError, 'interrupts'):
                    extract_reader_article(in_middle, URL)
                # Mentioning or quoting the contact line is not the same structure.
                quoted = page().replace(BODY[2], 'Tôi đọc được câu: “' + footer + '”')
                self.assertIn('Tôi đọc được câu:', extract_reader_article(quoted, URL)['text'])


if __name__ == '__main__':
    unittest.main()

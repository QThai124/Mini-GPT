import json
import unittest
from data.folk_html import extract_story,story_index


class FolkHTMLTests(unittest.TestCase):
    def test_inventory_key_order_and_incomplete(self):
        entries=[dict(divisionId='part',kind='story',muc=f'truyen-{i}',number=i,title=f'Truyện {i}') for i in range(1,59)]
        payload='1:'+json.dumps(dict(entries=entries),ensure_ascii=False)
        html='<script>self.__next_f.push('+json.dumps([1,payload],ensure_ascii=False)+')</script>'
        rows=story_index(html,'cham');self.assertEqual(len(rows),58);self.assertEqual(rows[-1]['number'],58)
        self.assertTrue(rows[-1]['url'].endswith('?muc=truyen-58'))
        with self.assertRaisesRegex(ValueError,'Incomplete'):story_index(html,'vietnam')

    def test_dialogue_inline_markup_and_tail(self):
        entry=dict(number=1,title='Truyện thử')
        narrative='Ngày xưa có một chàng trai đi tìm người em. '*6
        html='<p>Quảng cáo ngoài bài.</p><article><h2>1. Truyện thử</h2><p>'+narrative+'</p>'
        html+='<p>- Em ở đâu?</p><p>Chàng gọi <em>mãi</em><button aria-label="Chú thích 2">2</button>.</p>'
        html+='<h3>Khảo dị</h3><p>Không được nối bản khác vào đây.</p><h3>Chú thích</h3><p>Ghi chú.</p></article>'
        r=extract_story(html,entry)
        self.assertEqual(r['paragraphs'][1:],['- Em ở đâu?','Chàng gọi mãi.'])
        self.assertNotIn('Quảng cáo',r['text']);self.assertNotIn('bản khác',r['text'])
        self.assertEqual(r['removed_footnote_markers'],[dict(label='Chú thích 2',text='2')])
        self.assertEqual(r['excluded_tail'],'khảo dị')

    def test_wrong_identity_or_unknown_content_fails(self):
        entry=dict(number=1,title='Truyện thử');body='Một câu kể đủ dài. '*20
        with self.assertRaisesRegex(ValueError,'heading'):extract_story('<article><h2>2. Truyện khác</h2><p>'+body+'</p></article>',entry)
        for content in ['<h3>Phần không biết</h3>','<p><button>Đăng ký</button></p>']:
            with self.assertRaises(ValueError):extract_story('<article><h2>1. Truyện thử</h2><p>'+body+'</p>'+content+'</article>',entry)

    def test_heading_footnote_is_metadata_not_another_identity(self):
        entry=dict(number=1,title='Truyện thử');body='Một câu kể đủ dài. '*20
        html='<article><h2>1. Truyện<button aria-label="Chú thích 1">1</button> thử</h2><p>'+body+'</p></article>'
        row=extract_story(html,entry)
        self.assertEqual(row['text'],body.strip())
        self.assertEqual(row['removed_heading_footnote_markers'],[dict(label='Chú thích 1',text='1')])
        self.assertEqual(row['removed_footnote_markers'],[])
        with self.assertRaisesRegex(ValueError,'heading'):
            extract_story(html,dict(number=2,title='Truyện thử'))

    def test_quotation_lines_stay_between_their_introduction_and_explanation(self):
        entry=dict(number=1,title='Truyện thử');body='Một câu kể đủ dài. '*20
        html=('<article><h2>1. Truyện thử</h2><p>'+body+'</p><p>Câu hát trong dân gian:</p>'
              '<div class="bg-branding-gray rounded-lg p-4"><div>Dòng <em>thứ nhất</em>,</div>'
              '<div>Dòng thứ hai.<button aria-label="Chú thích 1">1</button></div></div>'
              '<p>là nói lên câu chuyện đó.</p><h3>Khảo dị</h3><div>Không lấy bản khác.</div></article>')
        row=extract_story(html,entry)
        self.assertEqual(row['paragraphs'][1:],['Câu hát trong dân gian:','Dòng thứ nhất,',
                                              'Dòng thứ hai.','là nói lên câu chuyện đó.'])
        self.assertEqual(row['quoted_blocks'],[dict(paragraph_start=2,lines=['Dòng thứ nhất,','Dòng thứ hai.'])])
        self.assertEqual(row['removed_footnote_markers'],[dict(label='Chú thích 1',text='1')])

    def test_unknown_block_cannot_be_silently_dropped_between_paragraphs(self):
        entry=dict(number=1,title='Truyện thử');body='Một câu kể đủ dài. '*20
        for middle in ['<div>Đoạn cần giữ.</div>','<ul><li>Đoạn cần giữ.</li></ul>',
                       'Đoạn cần giữ.',
                       '<div class="bg-branding-gray rounded-lg p-4"><div><div>Lồng sai.</div></div></div>']:
            with self.subTest(middle=middle),self.assertRaises(ValueError):
                extract_story('<article><h2>1. Truyện thử</h2><p>'+body+'</p>'+middle+'<p>Kết thúc.</p></article>',entry)

    def test_part_heading_and_footnote_section_are_metadata(self):
        entry=dict(number=1,title='Truyện thử');body='Một câu kể đủ dài. '*20
        html=('<article><h1>IX. Tình bạn<button aria-label="Chú thích 1">1</button></h1>'
              '<h2>1. Truyện thử</h2><p>'+body+'</p>'
              '<section aria-label="Chú thích"><p>Không lấy chú giải vào truyện.</p></section></article>')
        row=extract_story(html,entry)
        self.assertEqual(row['text'],body.strip())
        self.assertEqual(row['division_heading']['text'],'IX. Tình bạn')
        self.assertEqual(row['removed_footnote_markers'],[])
        self.assertEqual(row['excluded_tail'],'chú thích')


if __name__=='__main__':unittest.main()

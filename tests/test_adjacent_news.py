import copy
import hashlib
import unittest
from data.adjacent_news import join_adjacent_news


def records(source, parts):
    rows = []
    for i, part in enumerate(parts):
        start = source.index(part)
        rows.append(dict(id=str(i), article_id='7', group_id='g', split='train', source='news',
                         source_revision='fixed', source_content_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         raw_file='source.csv', raw_row=10, metadata={'url': 'https://example.org/a'},
                         source_span=[start, start + len(part)], text=part))
    return rows


class AdjacentNewsTests(unittest.TestCase):
    def test_adjacent_paragraphs_preserve_exact_source_and_parentage(self):
        parts=['Nam mang cây về nhà.', 'Em lấy chậu và đất.', 'Sau đó em tưới cây.']
        source=' '.join(parts);rows=records(source,parts);before=copy.deepcopy(rows)
        out=join_adjacent_news(rows[::-1],source,lambda text:len(text.split()),max_targets=30)
        self.assertEqual(rows,before)
        self.assertEqual(len(out),1);self.assertEqual(out[0]['text'],source)
        self.assertEqual(out[0]['parent_ids'],['0','1','2'])
        self.assertEqual(out[0]['source_span'],[0,len(source)])

    def test_caption_heading_or_excluded_sentence_cannot_be_bridged(self):
        first='Nam mang cây về nhà.';last='Sau đó em tưới cây.'
        for barrier in (' Ảnh: REUTERS ', ' Chăm sóc cây ', ' Một câu đã bị loại. '):
            source=first+barrier+last;rows=records(source,[first,last])
            out=join_adjacent_news(rows,source,lambda text:1)
            self.assertEqual([row['text'] for row in out],[first,last])

    def test_budget_does_not_drop_or_cut_existing_long_paragraphs(self):
        parts=['Một hai ba bốn.', 'Năm sáu bảy tám.', 'Chín mười mười một mười hai mười ba.']
        source=' '.join(parts);rows=records(source,parts)
        out=join_adjacent_news(rows,source,lambda text:len(text.split()),max_targets=9)
        self.assertEqual([row['parent_ids'] for row in out],[['0','1'],['2']])
        self.assertEqual(out[-1]['text'],parts[-1])

    def test_changed_split_source_or_text_fails_closed(self):
        source='Nam về nhà. Em ăn cơm.';rows=records(source,['Nam về nhà.','Em ăn cơm.'])
        for key,value in [('split','val'),('article_id','8'),('group_id','other'),('raw_row',11),('text','Text khác.')]:
            changed=copy.deepcopy(rows);changed[1][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                join_adjacent_news(changed,source,lambda text:1)
        with self.assertRaisesRegex(ValueError,'checksum'):
            join_adjacent_news(rows,source+' khác',lambda text:1)
        with self.assertRaisesRegex(ValueError,'overlapping'):
            join_adjacent_news(rows+[rows[0]],source,lambda text:1)


if __name__=='__main__':unittest.main()

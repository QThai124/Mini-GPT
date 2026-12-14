import json
from pathlib import Path
import tempfile
import unittest

from inference.retrieval import ReferenceSearch
from scripts.build_reference_index import build


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = [
            {
                'id': '1',
                'title': 'Đà Nẵng',
                'url': 'https://vi.wikipedia.org/wiki/Da_Nang',
                'text': 'Đà Nẵng là một thành phố ở Việt Nam. Đây là đoạn văn kiểm thử đủ dài để được lập chỉ mục và giữ nguyên nội dung nguồn.',
            },
            {
                'id': '2',
                'title': 'Hà Nội',
                'url': 'https://vi.wikipedia.org/wiki/Ha_Noi',
                'text': 'Hà Nội là thủ đô của Việt Nam. Đoạn dữ liệu kiểm thử này chỉ để xác nhận việc tìm kiếm và trích dẫn nguyên văn hoạt động đúng.',
            },
        ]
        self.corpus = self.root / 'data.jsonl'
        self.corpus.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in self.rows), encoding='utf-8')
        build([self.corpus], self.root / 'index')
        self.engine = ReferenceSearch(self.root / 'index')

    def test_accent_insensitive_lookup_quotes_exact_source(self):
        result = self.engine.search('Da Nang la gi?')
        self.assertEqual(result['status'], 'found')
        self.assertEqual(result['sources'][0]['title'], 'Đà Nẵng')
        self.assertIn(result['sources'][0]['excerpt'], self.rows[0]['text'])
        self.assertFalse(result['model_generated'])
        self.assertEqual(result['index_sha256'], self.engine.meta['database_sha256'])
        self.assertEqual(result['sources'][0]['url'], self.rows[0]['url'])

    def test_no_evidence_and_current_questions_abstain(self):
        for query in ('zxqvpl không tồn tại', 'zzzz thủ đô yyyyy'):
            self.assertEqual(self.engine.search(query)['status'], 'not_found')
        for query in ('Giá bitcoin hôm nay', 'Dân số Hà Nội năm 2026'):
            result = self.engine.search(query)
            self.assertEqual(result['status'], 'needs_current_source')
            self.assertEqual(result['sources'], [])

    def test_query_metacharacters_do_not_execute_sql(self):
        self.engine.search('"; DROP TABLE passages; -- Hà Nội')
        self.assertEqual(self.engine.search('Hà Nội')['status'], 'found')
        with self.assertRaises(ValueError):
            self.engine.search('')

    def test_modified_index_is_rejected(self):
        with (self.root / 'index/knowledge.sqlite').open('ab') as stream:
            stream.write(b'x')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            ReferenceSearch(self.root / 'index')

    def test_exact_accented_title_beats_homophone_and_uses_introduction(self):
        rows = [
            {
                'id': '3',
                'title': 'Dã Năng',
                'url': 'https://vi.wikipedia.org/wiki/Da_Nang_2',
                'text': 'Dã Năng là tên lịch sử dùng trong dữ liệu kiểm thử; tên này có cùng chuỗi ký tự khi bỏ dấu với thành phố Đà Nẵng.',
            },
            {**self.rows[0], 'text': self.rows[0]['text'] + '\n\n' + 'Đà Nẵng ' * 20},
        ]
        path = self.root / 'collision.jsonl'
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        build([path], self.root / 'collision')
        result = ReferenceSearch(self.root / 'collision').search('Đà Nẵng là gì?')
        self.assertEqual([r['title'] for r in result['sources']], ['Đà Nẵng'])
        self.assertEqual(result['sources'][0]['excerpt'], self.rows[0]['text'])

    def test_short_topic_requires_adjacent_words(self):
        # Both tokens occur in the same passage, but the compound topic does not.
        self.assertEqual(self.engine.search('thành Nội')['status'], 'not_found')

    def test_explicit_introduction_alias_is_retrievable(self):
        row = {
            'id': '4',
            'title': 'Carbon',
            'url': 'https://vi.wikipedia.org/wiki/Carbon',
            'text': 'Carbon hay Cacbon (tên gọi trong dữ liệu mẫu), là một nguyên tố hóa học. Đoạn này dùng để kiểm tra tên đồng nghĩa ghi rõ trong nguồn.',
        }
        path = self.root / 'alias.jsonl'
        path.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
        build([path], self.root / 'alias')
        result = ReferenceSearch(self.root / 'alias').search('Cacbon là gì?')
        self.assertEqual(result['sources'][0]['title'], 'Carbon')
        self.assertEqual(result['sources'][0]['excerpt'], row['text'])


if __name__ == '__main__':
    unittest.main()

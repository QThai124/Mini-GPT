import unittest

from data.prepare_quality_v5e6 import balanced_replay, paragraph_pair
from data.vi_tokenizer import load_text_tokenizer


class LanguageReplayTests(unittest.TestCase):
    def test_source_caps_preserve_real_qa_and_replay_without_using_evaluation(self):
        rows = [dict(id=f'{s}:{i}', source=s, kind=k, prompt=f'{s} {i}', response='x')
                for s, k in [('synthetic', 'reading'), ('qa', 'real_reading'),
                             ('mt', 'translated_reading'), ('v4_train_replay', 'known')]
                for i in range(5)]
        chosen = balanced_replay(rows, cap=2)
        self.assertEqual(len(chosen), 17)
        self.assertEqual({r['id'] for r in chosen}, {r['id'] for r in balanced_replay(list(reversed(rows)), cap=2)})

    def test_plain_prefix_suffix_reconstructs_complete_natural_paragraph(self):
        tok = load_text_tokenizer('outputs/quality-v5b1/tokenizer.json')
        text = ('Thư viện là nơi lưu giữ sách và nhiều loại tài liệu để phục vụ việc đọc và nghiên cứu. '
                'Người đọc có thể tìm thông tin, học tập và khám phá những chủ đề mới. '
                'Các tài liệu được sắp xếp theo chủ đề để thuận tiện cho việc tìm kiếm.')
        article = dict(id='123', url='https://example.org/source', title='Thư viện')
        row = paragraph_pair(article, text, tok, {'<bos>': 0, '<eos>': 1, '<pad>': 2}, 'train')
        self.assertIsNotNone(row)
        self.assertEqual(row['prompt'] + row['response'], text)
        self.assertTrue(row['response'].startswith(' '))
        self.assertNotIn('Câu hỏi:', row['prompt'])
        self.assertLessEqual(row['tokens'], 256)
        self.assertEqual(row['original_split'], 'train')
        self.assertIsNone(paragraph_pair(article, 'ngắn', tok, {'<bos>': 0, '<eos>': 1, '<pad>': 2}, 'train'))


if __name__ == '__main__': unittest.main()

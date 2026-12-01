import unittest

from data.prepare_quality_v5e7_corpus import window_hashes, protected_contexts, exclusion_reason, additional_prose


class CorpusExclusionTests(unittest.TestCase):
    def test_rolling_windows_match_individually_hashed_windows(self):
        words = 'một hai ba bốn năm sáu bảy tám chín mười'.split()
        for width in (1, 2, 4, 10):
            expected = [next(window_hashes(' '.join(words[i:i+width]), width)) for i in range(len(words)-width+1)]
            self.assertEqual(list(window_hashes(' '.join(words),width)),expected)
        self.assertEqual(list(window_hashes('ngắn',24)),[])

    def test_evaluation_matching_normalizes_unicode_punctuation_and_case(self):
        import unicodedata
        text = 'Học sinh đọc sách, cùng nhau tìm hiểu những kiến thức mới.'
        self.assertEqual(list(window_hashes(text,3)),list(window_hashes(unicodedata.normalize('NFD',text.upper()),3)))
        self.assertNotEqual(list(window_hashes(text,3)),list(window_hashes(text.replace('đọc','viết'),3)))

    def test_context_protection_does_not_inject_qa_answer_into_corpus_filter(self):
        rows = [dict(kind='reading',prompt='Đoạn văn: Có một câu.\nCâu hỏi: Gì?\nTrả lời:',response='nhãn'),
                dict(kind='known',prompt='Câu hỏi: Gì?\nTrả lời:',response='nhãn'),
                dict(kind='language_replay',prompt='Phần đầu',response=' phần sau')]
        self.assertEqual(list(protected_contexts(rows)),['Có một câu.','Phần đầu phần sau'])

    def test_existing_article_is_rejected_before_any_text_filter(self):
        self.assertEqual(exclusion_reason(dict(id='old'),{'old'},set(),set()),('existing_article',None))

    def test_embedded_evaluation_span_rejects_whole_new_article(self):
        sentence = 'Thư viện lưu giữ nhiều sách và tài liệu để người đọc tìm hiểu thông tin về thế giới xung quanh. '
        text = '\n\n'.join(prefix + sentence*5 for prefix in ('Trước hết, ', 'Tiếp theo, ', 'Cuối cùng, '))
        row = dict(id='new',url='https://example.org/wiki',title='Thư viện',text=text)
        reason, cleaned = exclusion_reason(row,set(),set(),set())
        self.assertIsNone(reason)
        self.assertIsNotNone(cleaned)
        protected = {list(window_hashes(cleaned))[30]}
        self.assertEqual(exclusion_reason(row,set(),set(),protected),('instruction_eval_24word_overlap',None))

    def test_image_caption_lines_do_not_become_language_targets(self):
        sentence = 'Thư viện lưu giữ nhiều sách và tài liệu để người đọc tìm hiểu thông tin về thế giới xung quanh. '
        prose = '\n\n'.join(prefix+sentence*5 for prefix in ('Trước hết, ', 'Tiếp theo, ', 'Cuối cùng, '))
        cleaned = additional_prose('nhỏ|phải|300px|Mô tả ảnh không thuộc thân bài.\n'+prose)
        self.assertIsNotNone(cleaned)
        self.assertNotIn('Mô tả ảnh',cleaned)
        self.assertNotIn('300px',cleaned)
        self.assertIn('Trước hết, '+sentence,cleaned)


if __name__ == '__main__': unittest.main()

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from data.wiki_prose import (prose_windows, normalize_source, line_rejection,
                             source_eligible, SOURCE_SPEC, REPOSITORY, REVISION, CONFIG)
from data.continuation_scope import verify_scope

P = ('Người dân trong làng thường trồng rau và chăm sóc vườn cây vào buổi sáng. '
     'Những luống rau được tưới nước đều đặn để có thể phát triển tốt trong mùa khô.')
Q = ('Buổi chiều, các em nhỏ đến trường để học đọc và học viết cùng thầy giáo. '
     'Sau giờ học, các em cùng nhau dọn dẹp lớp học rồi trở về nhà với gia đình.')
R = ('Khi mùa mưa đến, dòng sông mang theo phù sa bồi đắp cho những cánh đồng. '
     'Người nông dân bắt đầu chuẩn bị hạt giống để gieo trồng cho một vụ mùa mới.')


class WikiProseTests(unittest.TestCase):
    def test_exact_contiguous_spans_and_no_bridge_across_rejected_text(self):
        raw = P+'\n\n'+Q+'\nMột tiêu đề\n'+R+'\n\n'+P+'\nChú thích\n'+Q
        rows, counts, digest = prose_windows(raw, min_chars=200)
        source = normalize_source(raw)
        self.assertEqual([r['text'] for r in rows], [P+'\n\n'+Q, R+'\n\n'+P])
        self.assertEqual(digest, hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(counts, {'short_or_heading': 1, 'reference_tail': 1})
        for row in rows:
            a,b = row['source_span']
            self.assertEqual(source[a:b], row['text'])
            for c,d in row['paragraph_spans']:
                self.assertIn(source[c:d], [P,Q,R])

    def test_fragment_markup_lists_and_overlong_lines_break_context(self):
        bad = ['là một câu bị mất chủ ngữ. '+P, P+' [cần dẫn nguồn]',
               P+' (; , )', P.rstrip('.'), '• '+P, P*30]
        for item in bad:
            with self.subTest(item=item[:35]):
                self.assertIsNotNone(line_rejection(item))
                rows,_,_ = prose_windows(P+'\n'+item+'\n'+Q, min_chars=100)
                self.assertEqual([r['text'] for r in rows], [P,Q])

    def test_size_bound_preserves_all_valid_paragraphs_without_overlap(self):
        rows,_,_ = prose_windows(P+'\n\n'+Q+'\n\n'+R, min_chars=100, max_chars=200)
        self.assertEqual([r['text'] for r in rows], [P,Q,R])
        self.assertTrue(all(a['source_span'][1] < b['source_span'][0] for a,b in zip(rows,rows[1:])))

    def test_pinned_source_and_manifest_opt_in_fail_closed(self):
        row = dict(id='w', article_id='123', title='Vườn cây', source=REPOSITORY,
                   source_revision=REVISION, source_config=CONFIG,
                   data_category='vietnamese_wikipedia', url='https://vi.wikipedia.org/wiki/Vườn_cây', text=P)
        self.assertTrue(source_eligible(row))
        for key,value in [('source_revision','main'),('source_config','20231101.en'),
                          ('url','https://vi.wikipedia.org.evil/wiki/a'),
                          ('url','https://user@vi.wikipedia.org/wiki/a'),
                          ('url','https://vi.wikipedia.org:443/wiki/a'),('article_id','')]:
            self.assertFalse(source_eligible(dict(row, **{key:value})))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root/'train.jsonl'
            path.write_text(json.dumps(row)+'\n', encoding='utf-8')
            m = dict(scope=dict(allowed=['vietnamese_wikipedia'],initialization='random'),
                     split=dict(files=dict(train=dict(file='train.jsonl',articles=1,
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest()))))
            with self.assertRaisesRegex(ValueError,'Out-of-scope'): verify_scope(m,None,root)
            m['scope']['wikipedia_source'] = copy.deepcopy(SOURCE_SPEC)
            self.assertEqual(verify_scope(m,None,root)['rows_by_category'], {'vietnamese_wikipedia':1})
            m['scope']['wikipedia_source']['revision'] = 'main'
            with self.assertRaisesRegex(ValueError,'Wikipedia source'): verify_scope(m,None,root)


if __name__ == '__main__': unittest.main()

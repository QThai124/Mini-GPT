import hashlib,json,tempfile,unittest
from pathlib import Path
from data.continuation_scope import verify_scope


class ContinuationScopeTests(unittest.TestCase):
    def test_dantri_requires_separate_pinned_opt_in(self):
        from data.dantri_prose import SOURCE_SPEC
        from data.vnexpress_prose import SOURCE_SPEC as OLD_SPEC
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'train.jsonl'
            row=dict(id='dantri',source=SOURCE_SPEC['repository'],source_revision=SOURCE_SPEC['revision'],
                     source_subset='dantri',data_category='vietnamese_news',title='Câu chuyện gia đình',
                     url='https://dantri.com.vn/doi-song/cau-chuyen-12345.htm')
            def manifest(opt_in=True):
                path.write_text(json.dumps(row)+'\n',encoding='utf-8')
                scope=dict(allowed=['vietnamese_news'],initialization='random',additional_news_source=OLD_SPEC)
                if opt_in:scope['dantri_news_source']=SOURCE_SPEC
                return dict(scope=scope,split=dict(files=dict(train=dict(file='train.jsonl',
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),articles=1))))
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(False),None,root)
            self.assertEqual(verify_scope(manifest(),None,root)['rows_by_category'],{'vietnamese_news':1})
            for key,value in [('source_revision','main'),('source_subset','all'),
                              ('url','https://dantri.com.vn/kinh-doanh/cau-chuyen-12345.htm')]:
                previous=row[key];row[key]=value
                with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(),None,root)
                row[key]=previous
            m=manifest();m['scope']['dantri_news_source']=dict(SOURCE_SPEC,revision='main')
            with self.assertRaisesRegex(ValueError,'Dan Tri news source'):verify_scope(m,None,root)

    def test_additional_news_requires_explicit_pinned_manifest_opt_in(self):
        from data.vnexpress_prose import SOURCE_SPEC,REPOSITORY,REVISION,SUBSET
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'train.jsonl'
            row=dict(id='new-news',source=REPOSITORY,source_revision=REVISION,source_subset=SUBSET,
                     data_category='vietnamese_news',title='Câu chuyện gia đình',
                     url='https://vnexpress.net/cau-chuyen-gia-dinh-12345.html')
            def manifest(opt_in=True):
                path.write_text(json.dumps(row)+'\n',encoding='utf-8')
                scope=dict(allowed=['vietnamese_news'],initialization='random')
                if opt_in:scope['additional_news_source']=SOURCE_SPEC
                return dict(scope=scope,split=dict(files=dict(train=dict(file='train.jsonl',
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),articles=1))))
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(False),None,root)
            self.assertEqual(verify_scope(manifest(),None,root)['rows_by_category'],{'vietnamese_news':1})
            for key,value in [('source_revision','main'),('source_subset','all'),
                              ('source','tmnam20/Vietnamese-Book-Corpus'),('url','https://video.vnexpress.net/x-12345.html')]:
                previous=row[key];row[key]=value
                with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(),None,root)
                row[key]=previous
            m=manifest();m['scope']['additional_news_source']=dict(SOURCE_SPEC,revision='main')
            with self.assertRaisesRegex(ValueError,'additional news source'):verify_scope(m,None,root)

    def test_news_expansion_is_manifest_specific_and_fail_closed(self):
        from data.news_prose import REPOSITORY, REVISION
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'train.jsonl'
            row=dict(id='science',source=REPOSITORY,source_revision=REVISION,data_category='vietnamese_news',
                     metadata=dict(category='Khoa học công nghệ',publisher='Thanh Niên',url='https://thanhnien.vn/article.htm'))
            p.write_text(json.dumps(row)+'\n',encoding='utf-8')
            m=dict(scope=dict(allowed=['vietnamese_news'],initialization='random'),
                   split=dict(files=dict(train=dict(file='train.jsonl',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),articles=1))))
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(m,None,root)
            m['scope']['news_categories']=['Khoa học công nghệ']
            self.assertEqual(verify_scope(m,None,root)['rows_by_category'],{'vietnamese_news':1})
            for categories in [[], 'Khoa học công nghệ', ['unknown'], ['Khoa học công nghệ']*2, [None], [[]]]:
                m['scope']['news_categories']=categories
                with self.assertRaisesRegex(ValueError,'news category'):verify_scope(m,None,root)

    def test_wrong_parent_and_disguised_novel_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);init=root/'init.pt';init.write_bytes(b'wiki-parent')
            rows=[dict(id='w',source='v3-wikipedia-train',data_category='vietnamese_wikipedia',text='Wiki'),
                  dict(id='f',source='vietgpt/truyencotich_vi',data_category='vietnamese_fairy_tales',
                       title='Cây khế',text='Ngày xưa có hai anh em.',metadata=dict(type='Truyện cổ tích Việt Nam',url='https://truyencotich.top/doc-truyen/cay-khe'))]
            path=root/'train.jsonl'
            def manifest():
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
                return dict(scope=dict(allowed=['vietnamese_wikipedia','vietnamese_fairy_tales'],parent_checkpoint_sha256=hashlib.sha256(b'wiki-parent').hexdigest()),
                    split=dict(files=dict(train=dict(file='train.jsonl',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),articles=2))))
            self.assertEqual(sum(verify_scope(manifest(),init,root)['rows_by_category'].values()),2)
            init.write_bytes(b'general-books-parent')
            with self.assertRaisesRegex(ValueError,'lineage'):verify_scope(manifest(),init,root)
            init.write_bytes(b'wiki-parent');rows[1]['source']='tmnam20/Vietnamese-Book-Corpus'
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(),init,root)
            rows[1]['source']='vietgpt/truyencotich_vi';rows[1]['metadata']['type']='Quà tặng cuộc sống'
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(),init,root)

    def test_historical_manifest_remains_unchanged(self):
        self.assertIsNone(verify_scope({},'not-opened.pt'))

    def test_random_initialization_cannot_smuggle_a_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root/'train.jsonl'
            p.write_text(json.dumps(dict(id='w',source='v3-wikipedia-train',data_category='vietnamese_wikipedia'))+'\n',encoding='utf-8')
            m = dict(scope=dict(allowed=['vietnamese_wikipedia'],initialization='random'),
                     split=dict(files=dict(train=dict(file='train.jsonl',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),articles=1))))
            self.assertIsNone(verify_scope(m,None,root)['parent_checkpoint_sha256'])
            with self.assertRaisesRegex(ValueError,'cannot have a parent'):verify_scope(m,'external.pt',root)
            m['scope']['parent_checkpoint_sha256']='hidden-ancestor'
            with self.assertRaisesRegex(ValueError,'cannot have a parent'):verify_scope(m,None,root)
            del m['scope']['parent_checkpoint_sha256']
            m['scope']['initialization']='unknown'
            with self.assertRaisesRegex(ValueError,'Unsupported initialization'):verify_scope(m,None,root)
            del m['scope']['initialization']
            with self.assertRaisesRegex(ValueError,'requires the locked parent'):verify_scope(m,None,root)

    def test_wiki_only_control_and_forbidden_category(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);init=root/'init.pt';init.write_bytes(b'wiki')
            p=root/'train.jsonl';p.write_text(json.dumps(dict(id='w',source='v3-wikipedia-train',data_category='vietnamese_wikipedia'))+'\n',encoding='utf-8')
            m=dict(scope=dict(allowed=['vietnamese_wikipedia'],parent_checkpoint_sha256=hashlib.sha256(b'wiki').hexdigest()),split=dict(files=dict(train=dict(file='train.jsonl',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),articles=1))))
            self.assertEqual(verify_scope(m,init,root)['rows_by_category'],{'vietnamese_wikipedia':1})
            m['scope']['allowed']=['generic_novels']
            with self.assertRaisesRegex(ValueError,'Unsupported'):verify_scope(m,init,root)

    def test_news_label_requires_source_revision_and_publisher(self):
        from data.news_prose import REPOSITORY, REVISION
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);init=root/'init.pt';init.write_bytes(b'wiki')
            p=root/'train.jsonl'
            row=dict(id='n',source=REPOSITORY,source_revision=REVISION,data_category='vietnamese_news',
                     metadata=dict(category='Đời sống',publisher='Thanh Niên',url='https://thanhnien.vn/article.htm'))
            def manifest():
                p.write_text(json.dumps(row)+'\n',encoding='utf-8')
                return dict(scope=dict(allowed=['vietnamese_news'],parent_checkpoint_sha256=hashlib.sha256(b'wiki').hexdigest()),
                            split=dict(files=dict(train=dict(file='train.jsonl',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),articles=1))))
            self.assertEqual(verify_scope(manifest(),init,root)['rows_by_category'],{'vietnamese_news':1})
            row['metadata']['url']='https://unrelated.example/article'
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(manifest(),init,root)


if __name__=='__main__':unittest.main()

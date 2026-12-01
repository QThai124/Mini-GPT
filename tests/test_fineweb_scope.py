import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from data.continuation_scope import verify_scope
from data.fineweb_scope import TRAINING_SOURCE_SPEC,training_row_eligible
from data.fineweb_news import RAW_FILES
P=('Buổi chiều, Lan trở về căn nhà nhỏ và nhìn thấy mẹ đang chuẩn bị bữa tối cho mọi người. '
   'Cô đặt chiếc túi lên bàn rồi nhẹ nhàng kể lại những chuyện đã xảy ra trong ngày hôm đó.')
Q=('Ngoài sân, những tán cây khẽ lay động trong gió và vài đứa trẻ đang cùng nhau chơi đùa. '
   'Lan mở cửa sổ để đón ánh sáng, còn mẹ tiếp tục xếp bát đũa và chờ những người thân trở về.')


def row_fixture():
    filename,digest=next(iter(RAW_FILES.items()));text=P+'\n'+Q
    return dict(id='fineweb-7-0',source=TRAINING_SOURCE_SPEC['repository'],source_revision=TRAINING_SOURCE_SPEC['revision'],
      source_config='vie_Latn',source_split='train',source_file=filename,source_file_sha256=digest,language='vie',language_script='Latn',language_score=.99,
      url='http://m.vietnamnet.vn/vn/doi-song/example-123.html',split='train',data_category='vietnamese_news',raw_row=7,
      group_id='fineweb-source-7',source_identity_audit_sha256='a'*64,source_sha256='b'*64,
      capture_id='<urn:uuid:00000000-0000-0000-0000-000000000007>',
      capture_proof=dict(method='live_original_publisher',body_sha256='c'*64,article_identity_verified=True,historical_capture_verified=False,
        final_url='https://vietnamnet.vn/example-123.html',canonical_url='https://vietnamnet.vn/example-123.html',timestamp='2026-12-01T00:00:00+00:00'),
      text=text,source_span=[10,10+len(text)],paragraph_spans=[[10,10+len(P)],[11+len(P),10+len(text)]])


class FineWebScopeTests(unittest.TestCase):
    def test_opt_in_and_pinned_identity_audit_are_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'train.jsonl';row=row_fixture();path.write_text(json.dumps(row)+'\n',encoding='utf8')
            m=dict(scope=dict(allowed=['vietnamese_news'],initialization='random'),split=dict(files=dict(train=dict(file='train.jsonl',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),articles=1))))
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(m,None,root)
            m['scope']['fineweb_news_source']=TRAINING_SOURCE_SPEC
            with self.assertRaisesRegex(ValueError,'article-identity audit'):verify_scope(m,None,root)
            m['scope']['fineweb_identity_audit_sha256']='a'*64
            self.assertEqual(verify_scope(m,None,root)['rows_by_category'],{'vietnamese_news':1})
            m['scope']['fineweb_identity_audit_sha256']='d'*64
            with self.assertRaisesRegex(ValueError,'Out-of-scope'):verify_scope(m,None,root)
            m['scope']['fineweb_news_source']=dict(TRAINING_SOURCE_SPEC,revision='main')
            with self.assertRaisesRegex(ValueError,'FineWeb news source'):verify_scope(m,None,root)

    def test_unreviewed_raw_text_and_spliced_spans_are_rejected(self):
        row=row_fixture();self.assertTrue(training_row_eligible(row,'a'*64))
        for field,value in [('group_id','fineweb-news-7'),('source_identity_audit_sha256','d'*64),('raw_row',True),
                            ('split','test'),('source_span',[10,100]),('paragraph_spans',[[10,30],[35,10+len(row['text'])]]),
                            ('source','unrelated-corpus'),('capture_id','invented'),('source_sha256','')]:
            with self.subTest(field=field):self.assertFalse(training_row_eligible(dict(row,**{field:value}),'a'*64))
        for field,value in [('method','historical_warc'),('historical_capture_verified',True),('article_identity_verified',False),
                            ('canonical_url','https://vietnamnet.vn/other-999.html'),('timestamp','2026-12-01T00:00:00')]:
            changed=copy.deepcopy(row);changed['capture_proof'][field]=value
            with self.subTest(field=field):self.assertFalse(training_row_eligible(changed,'a'*64))


if __name__=='__main__':unittest.main()

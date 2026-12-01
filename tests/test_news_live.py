import hashlib,unittest
from data.news_live import publisher_article_key,verify_live_capture
from data.fineweb_news import REPOSITORY,REVISION,RAW_FILES


class LiveNewsTests(unittest.TestCase):
    def fixture(self):
        name,digest=next(iter(RAW_FILES.items()))
        expected=dict(url='http://m.vietnamnet.vn/vn/doi-song/story-123.html',source=REPOSITORY,
            source_revision=REVISION,source_config='vie_Latn',source_split='train',source_file=name,
            source_file_sha256=digest,language='vie',language_script='Latn',language_score=.99)
        body=b'<html><head><link rel="canonical" href="https://vietnamnet.vn/story-123.html"></head><body></body></html>'
        meta=dict(status=200,final_url='https://vietnamnet.vn/story-123.html',timestamp='2026-12-01T00:00:00+00:00',
                  headers={'Content-Type':'text/html; charset=utf-8'},encoding='utf-8',sha256=hashlib.sha256(body).hexdigest())
        return body,meta,expected

    def test_mobile_and_legacy_redirect_preserves_publisher_id(self):
        body,meta,expected=self.fixture();page,proof=verify_live_capture(body,meta,expected)
        self.assertEqual(page,body.decode());self.assertFalse(proof['historical_capture_verified'])
        self.assertEqual(publisher_article_key(expected['url']),publisher_article_key(meta['final_url']))

    def test_wrong_article_publisher_scheme_or_nonarticle_rejected(self):
        body,meta,expected=self.fixture()
        for url in ['https://vietnamnet.vn/story-124.html','https://vnexpress.net/story-123.html',
                    'http://vietnamnet.vn/story-123.html','https://vietnamnet.vn.evil.test/story-123.html',
                    'https://vietnamnet.vn/tag-123.html']:
            with self.subTest(url=url),self.assertRaises(ValueError):verify_live_capture(body,dict(meta,final_url=url),expected)

    def test_integrity_status_content_type_timezone_and_canonical_required(self):
        body,meta,expected=self.fixture()
        for changed in [dict(meta,sha256='0'*64),dict(meta,status=403),dict(meta,headers={'Content-Type':'application/json'}),
                        dict(meta,timestamp='2026-12-01T00:00:00')]:
            with self.assertRaises(ValueError):verify_live_capture(body,changed,expected)
        for changed_body in [body.replace(b'123',b'456'),b'<html><body>Missing canonical</body></html>']:
            with self.assertRaises(ValueError):verify_live_capture(changed_body,dict(meta,sha256=hashlib.sha256(changed_body).hexdigest()),expected)
        with self.assertRaises(ValueError):verify_live_capture(body,meta,expected,max_bytes=5)


if __name__=='__main__':unittest.main()

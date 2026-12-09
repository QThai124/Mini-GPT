import unittest
from data.news_advertising import advertising_blocks, AdvertisingMatcher


class NewsAdvertisingTests(unittest.TestCase):
    def test_container_identity_not_brand_or_keyword(self):
        page=('<div class="box_quangcao">Outside page ad.</div>'
              '<article class="fck_detail"><p>FUNiX quảng cáo được nhắc trong bài.</p>'
              '<div class="box_quangcao list_news">Giới thiệu&nbsp;'
              '<div class="box_quangcao">một chương trình.</div></div></article>')
        self.assertEqual(advertising_blocks(page,'vnexpress.net'),['Giới thiệu một chương trình.'])
        with self.assertRaises(ValueError):advertising_blocks(page,'unknown')

    def test_long_literal_match_not_general_brand_reference(self):
        import unicodedata
        block = ' '.join('tiếng'+str(i) for i in range(50))
        matcher = AdvertisingMatcher([block])
        middle = ' '.join(block.split()[5:37])
        for text in (middle, unicodedata.normalize('NFD', middle.upper()).replace(' ', '\n')):
            self.assertEqual(matcher.match(text)['normalized_span'], middle)
        self.assertIsNone(matcher.match('FUNiX quảng cáo được nhắc trong bài.'))
        self.assertIsNone(matcher.match(' '.join(block.split()[:31])))
        self.assertIsNone(matcher.match(' '.join(block.split()[:16]+['đổi']+block.split()[17:32])))
        with self.assertRaises(ValueError):AdvertisingMatcher(['Quá ngắn'])

    def test_whole_group_subset_and_capture_guard(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from scripts.analysis.refine_continuation_advertising import refine
        from scripts.analysis.analyze_continuation_learning import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data').mkdir();(root/'data/news_advertising.py').write_text('fixture')
            capture_dir=root/'captures'/'g1';capture_dir.mkdir(parents=True)
            ad=' '.join('tiếng'+str(i) for i in range(40))
            capture=capture_dir/'capture.html'
            capture.write_text('<article class="fck_detail"><div class="box_quangcao">'+ad+'</div></article>',encoding='utf8')
            url='https://vnexpress.net/fixture.html'
            (capture_dir/'receipt.json').write_text(json.dumps(dict(url=url,http_status=200,sha256=sha256(capture))))
            evidence=[dict(group_id='g1',url=url,capture_sha256=sha256(capture),index=0,text=ad,text_sha256=hashlib.sha256(ad.encode()).hexdigest())]
            ep=root/'evidence.json';ep.write_text(json.dumps(evidence))
            rows=[dict(id='a',source='tmnam20/Vietnamese-News',group_id='g1',text=ad,targets_with_eos=40),
                  dict(id='b',source='tmnam20/Vietnamese-News',group_id='g1',text='Đoạn hợp lệ.',targets_with_eos=4),
                  dict(id='c',source='tmnam20/Vietnamese-News',group_id='g2',text='FUNiX được nhắc tới.',targets_with_eos=5),
                  dict(id='d',source='wikimedia/wikipedia',group_id='g1',text=ad,targets_with_eos=40)]
            raw=[(json.dumps(row,ensure_ascii=False)+'\r\n').encode() for row in rows]
            (root/'train.jsonl').write_bytes(b''.join(raw))
            heldout=dict(file='absent.jsonl',sha256='unchanged')
            manifest=dict(version='fixture',split=dict(files=dict(train=dict(file='train.jsonl',sha256=sha256(root/'train.jsonl'),articles=4,expected_targets_with_eos=89),val=heldout,test=heldout)))
            mp=root/'manifest.json';mp.write_text(json.dumps(manifest))
            audit=refine(root,mp,ep,root/'captures',root/'candidate')
            self.assertEqual(audit['removed_groups'],1)
            self.assertEqual((root/'candidate/train.jsonl').read_bytes(),b''.join(raw[2:]))
            self.assertEqual(json.loads((root/'candidate/manifest.json').read_text())['split']['files']['test'],heldout)
            capture.write_text('changed')
            with self.assertRaises(ValueError):refine(root,mp,ep,root/'captures',root/'other')
            self.assertFalse((root/'other').exists())


if __name__=='__main__':unittest.main()

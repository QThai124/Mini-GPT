import json
from pathlib import Path
import tempfile
import unittest

from data.news_navigation import news_navigation_reason
from scripts.analysis.analyze_continuation_learning import sha256
from scripts.analysis.refine_continuation_navigation import refine


class NavigationTests(unittest.TestCase):
    dirty = 'Bà biểu diễn hơn ba mươi năm. Một số tin tức nổi bật: Ca sĩ giữ vững sức hút; Chương trình hoãn phát sóng; Nghệ sĩ bị tố bán hàng giả.'

    def test_observed_transition_and_nfc(self):
        import unicodedata
        for text in (self.dirty, unicodedata.normalize('NFD', self.dirty), self.dirty.upper()):
            self.assertEqual(news_navigation_reason(text), 'explicit_news_roundup_transition')

    def test_ordinary_prose_and_quotes_kept(self):
        for text in ['Anh kể một số tin tức nổi bật trong ngày cho mẹ nghe.',
                     'Một số tin tức nổi bật: chỉ có một câu chuyện ở đây.',
                     'Bài báo nói về một số tin tức nổi bật: chuyện thứ nhất; chuyện thứ hai; chuyện thứ ba.',
                     'Anh nói: “Một số tin tức nổi bật: chuyện thứ nhất; chuyện thứ hai; chuyện thứ ba.”',
                     'Có ba người; mỗi người một việc; mọi người đều vui.']:
            self.assertIsNone(news_navigation_reason(text))

    def test_whole_group_subset_preserves_bytes_and_heldout_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'data').mkdir()
            (root/'data/news_navigation.py').write_text('test fixture')
            rows = [dict(id='a', group_id='g1', source='VLUS06/VietOnlineNews', text=self.dirty, targets_with_eos=20),
                    dict(id='b', group_id='g1', source='VLUS06/VietOnlineNews', text='Một đoạn tốt.', targets_with_eos=4),
                    dict(id='c', group_id='g2', source='VLUS06/VietOnlineNews', text='Một đoạn khác.', targets_with_eos=4),
                    dict(id='d', group_id='g1', source='wikimedia/wikipedia', text=self.dirty, targets_with_eos=20)]
            raw = [(json.dumps(r, ensure_ascii=False)+'\r\n').encode() for r in rows]
            (root/'train.jsonl').write_bytes(b''.join(raw))
            heldout = dict(file='not-present-val.jsonl', sha256='locked', articles=2)
            manifest = dict(version='fixture', split=dict(files=dict(
                train=dict(file='train.jsonl', sha256=sha256(root/'train.jsonl'), articles=4, expected_targets_with_eos=48),
                val=heldout, test=dict(file='not-present-test.jsonl', sha256='locked-test'))))
            path = root/'manifest.json'
            path.write_text(json.dumps(manifest))
            audit = refine(root, path, root/'candidate')
            self.assertEqual((root/'candidate/train.jsonl').read_bytes(), b''.join(raw[2:]))
            self.assertEqual(audit['removed_groups'], 1)
            self.assertEqual(audit['removed_targets_by_source']['VLUS06/VietOnlineNews'], 24)
            self.assertEqual(json.loads((root/'candidate/manifest.json').read_text())['split']['files']['val'], heldout)
            with self.assertRaises(ValueError):
                refine(root, path, root/'candidate')


if __name__ == '__main__':
    unittest.main()

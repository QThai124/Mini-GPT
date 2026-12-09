import json
from pathlib import Path
import tempfile
import unittest
from scripts.analysis.reweight_continuation_news import build, digest


class NewsReweightingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = [dict(id=str(i), text='Nguồn gốc '+str(i), split='train',
                     data_category='vietnamese_news', targets_with_eos=10+i) for i in range(3)]
        self.lines = [(json.dumps(r, ensure_ascii=False)+'\n').encode() for r in rows]
        (self.root/'parent').write_bytes(b''.join(self.lines))
        (self.root/'focus').write_bytes(self.lines[1])
        manifest = dict(scope={'allowed':['vietnamese_news']}, split={'files':{
            'train':dict(file='parent', sha256=digest(self.root/'parent'), articles=3, expected_targets_with_eos=33),
            'val':dict(file='untouched', sha256='heldout')}})
        (self.root/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

    def run_build(self, **kw):
        return build(self.root, self.root/'manifest.json', self.root/'focus',
                     kw.get('sha', digest(self.root/'focus')), self.root/'out', kw.get('copies',2))

    def test_exact_prefix_replay_counts_and_preserved_validation(self):
        result=self.run_build()
        self.assertEqual((self.root/'out/train.jsonl').read_bytes(),b''.join(self.lines)+self.lines[1]*2)
        self.assertEqual(result['split']['files']['train']['expected_targets_with_eos'],55)
        self.assertEqual(result['split']['files']['train']['articles'],5)
        self.assertEqual(result['split']['files']['val'],{'file':'untouched','sha256':'heldout'})
        self.assertEqual(result['scope'],{'allowed':['vietnamese_news']})

    def test_reject_changed_focus_even_when_focus_hash_matches(self):
        (self.root/'focus').write_bytes(self.lines[1].replace(b'11',b'12'))
        with self.assertRaisesRegex(ValueError,'byte-exact'):self.run_build()
        self.assertFalse((self.root/'out').exists())

    def test_reject_wrong_focus_or_parent_hash(self):
        with self.assertRaisesRegex(ValueError,'Focus hash'):self.run_build(sha='wrong')
        (self.root/'parent').write_bytes(b''.join(self.lines)+b'\n')
        with self.assertRaisesRegex(ValueError,'Parent hash'):self.run_build()

    def test_reject_heldout_duplicate_missing_and_invalid_count(self):
        for content in (self.lines[1].replace(b'train',b'val'), self.lines[1]*2,
                        self.lines[1].replace(b'"1"',b'"99"')):
            with self.subTest(content=content):
                (self.root/'focus').write_bytes(content)
                with self.assertRaises(ValueError):self.run_build()
                self.assertFalse((self.root/'out').exists())
        (self.root/'focus').write_bytes(self.lines[1])
        for count in (0,-1,True,1.5):
            with self.subTest(count=count),self.assertRaises(ValueError):self.run_build(copies=count)

    def test_no_overwrite(self):
        self.run_build()
        before=(self.root/'out/train.jsonl').read_bytes()
        with self.assertRaisesRegex(ValueError,'new output'):self.run_build()
        self.assertEqual(before,(self.root/'out/train.jsonl').read_bytes())


if __name__ == '__main__':
    unittest.main()

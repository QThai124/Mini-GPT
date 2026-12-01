import json
from pathlib import Path
import tempfile
import unittest

from inference.results import save_result


class ResultTests(unittest.TestCase):
    def test_repeated_exports_preserve_unicode_and_previous_files(self):
        with tempfile.TemporaryDirectory() as folder:
            value={'text':'Hà Nội và Đà Nẵng','sources':[{'url':'https://vi.wikipedia.org/wiki/Hanoi'}]}
            a=save_result(value,folder=folder,kind='reference')
            b=save_result(value,folder=folder,kind='reference')
            self.assertNotEqual(a,b)
            self.assertEqual(json.loads(a.read_text(encoding='utf-8')),value)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            self.assertEqual(len(list(Path(folder).glob('*.json'))),2)


if __name__=='__main__':unittest.main()

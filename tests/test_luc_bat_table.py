"""LaTeX rows of the lục bát form table."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.analysis.luc_bat_table import percent, table


def generated(primary, samples=6):
    return {
        'summary': {
            'samples': samples,
            'length_ok': 1.0,
            'tones_ok': 0.5,
            'rhyme_strict': 0.25,
            'rhyme_lenient': 0.5,
            'copied': 0.0,
            'primary': primary,
        }
    }


class LucBatTableTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding='utf-8')
        return str(path)

    def test_percent(self):
        self.assertEqual(
            [percent(0.93), percent(0.00058), percent(0.0), percent(1.0), percent(None)],
            ['93,0', '0,06', '0,0', '100,0', '–'],
        )

    def test_rows_average_seeds_and_read_metric_files(self):
        seeds = [self.write('a.json', generated(0.2)), self.write('b.json', generated(0.4))]
        metric = self.write(
            'real.json',
            {
                'pairs': 2,
                'length_ok': 1.0,
                'tones_ok': 1.0,
                'rhyme_strict': 0.5,
                'rhyme_lenient': 1.0,
                'passed': 0.5,
                'copied': 0.0,
                'rows': [],
            },
        )
        text = table([['Câu thật', '–', metric], ['---'], ['GPT', 'lấy mẫu', *seeds]])
        rows = [line for line in text.splitlines() if line.endswith(r'\\') and '&' in line]
        self.assertEqual(rows[1], r'Câu thật & – & 2 & 100,0 & 100,0 & 50,0 & 100,0 & – & \textbf{50,0}\\')
        self.assertEqual(rows[2], r'GPT & lấy mẫu & 6 & 100,0 & 50,0 & 25,0 & 50,0 & 0,0 & \textbf{30,0}\\')
        self.assertEqual(text.count(r'\midrule'), 2)
        self.assertEqual(
            sum(line.startswith('% ') and line.endswith('.json ' + line.split()[-1]) for line in text.splitlines()), 3
        )

    def test_rejects_runs_of_different_size(self):
        files = [self.write('a.json', generated(0.2, 6)), self.write('b.json', generated(0.2, 3))]
        with self.assertRaises(ValueError):
            table([['GPT', 'lấy mẫu', *files]])
        with self.assertRaises(ValueError):
            table([['GPT', 'lấy mẫu']])


if __name__ == '__main__':
    unittest.main()

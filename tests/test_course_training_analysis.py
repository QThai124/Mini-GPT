import gzip
import json
from pathlib import Path
import unittest
from scripts.analysis.course_training_analysis import audit_metrics


class HistoricalLogTests(unittest.TestCase):
    def test_original_log_passes_and_reordered_update_fails(self):
        root = Path(__file__).resolve().parents[1]
        archive = (
            root / 'outputs/course-training-analysis-20261129-r2/historical-logs/gpt_small-seed42/metrics.jsonl.gz'
        )
        with gzip.open(archive, 'rt', encoding='utf-8') as f:
            rows = [json.loads(s) for s in f]
        folder = root / 'outputs/multiseed-5090/gpt_small-seed42'
        summary = json.loads((folder / 'summary.json').read_text())
        val = json.loads((folder / 'validation.json').read_text())
        result = audit_metrics(rows, summary, val)
        self.assertEqual(result['targets'], 21470230)
        rows[100], rows[101] = rows[101], rows[100]
        with self.assertRaisesRegex(ValueError, 'reordered'):
            audit_metrics(rows, summary, val)

    def test_final_summary_cannot_replace_the_selected_checkpoint(self):
        root = Path(__file__).resolve().parents[1]
        with gzip.open(
            root / 'outputs/course-training-analysis-20261129-r2/historical-logs/gpt_small-seed42/metrics.jsonl.gz',
            'rt',
            encoding='utf-8',
        ) as f:
            rows = [json.loads(s) for s in f]
        folder = root / 'outputs/multiseed-5090/gpt_small-seed42'
        summary = json.loads((folder / 'summary.json').read_text())
        val = json.loads((folder / 'validation.json').read_text())
        val.update(step=5630, mean_nll=summary['last_validation']['mean_nll'])
        with self.assertRaisesRegex(ValueError, 'best logged validation'):
            audit_metrics(rows, summary, val)

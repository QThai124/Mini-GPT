"""Prevent accidental comparisons across tokenizers, splits or smoke runs."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts.analysis.summarize_results import comparable_rows


class ResultSummaryTests(unittest.TestCase):
    def test_comparability_guards(self):
        base = {"model": "gpt", "parameters": 100, "seed": 42, "step": 20,
                "data_version": "fixture", "manifest_sha256": "m", "tokenizer_sha256": "t",
                "split_sha256": {"train": "a", "val": "b", "test": "c"}, "context_length": 128,
                "split": "test", "n_scored_tokens": 10, "mean_nll": 2., "sum_nll": 20.,
                "perplexity": math.exp(2.), "purpose": "experiment"}
        with tempfile.TemporaryDirectory() as folder:
            first, second = (Path(folder) / name for name in ("first.json", "second.json"))
            first.write_text(json.dumps(base))
            second.write_text(json.dumps({**base, "model": "lstm"}))
            self.assertEqual(len(comparable_rows([first, second])), 2)
            for changes in ({"tokenizer_sha256": "other"}, {"split": "val"},
                            {"n_scored_tokens": 9}, {"context_length": 64},
                            {"purpose": "smoke_only_not_final_benchmark"}, {"perplexity": 1.}):
                with self.subTest(changes=changes):
                    second.write_text(json.dumps({**base, **changes}))
                    with self.assertRaises(ValueError):
                        comparable_rows([first, second])
            second.write_text(json.dumps({**base, "purpose": "smoke_only_not_final_benchmark"}))
            self.assertEqual(comparable_rows([second], allow_smoke=True)[0]["purpose"],
                             "smoke_only_not_final_benchmark")


if __name__ == "__main__":
    unittest.main()

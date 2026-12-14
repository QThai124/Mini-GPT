"""Out-of-domain prompt check: the NLL statistic, length buckets, thresholds and warnings."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from inference.engine import InferenceEngine
from inference.prompt_check import (
    BUCKETS,
    THRESHOLDS,
    bucket_index,
    judge,
    lacks_vietnamese_letters,
    load_thresholds,
    prompt_nll,
    warning_text,
)
from scripts.analysis.calibrate_prompt_check import article_prompts, upper_quantile
from scripts.export_model import export_model
from train.checkpoint import save_checkpoint
from train.common import create_model, data_provenance

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("outputs/v2-grouped/manifest.json")
ENTRY = {"quantile": 0.95, "thresholds": [7.5, 7.0, 6.0, 5.5, 5.0]}


class PromptNllTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5)
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        config = {
            "model_type": "gpt",
            "vocab_size": 8192,
            "context_length": 128,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
            "pad_token_id": 2,
        }
        save_checkpoint(
            root / "model.pt",
            {
                "model": create_model(config).state_dict(),
                "model_config": config,
                "provenance": data_provenance(ROOT, MANIFEST),
                "state": {"step": 1},
            },
        )
        export_model(root / "model.pt", MANIFEST, root / "bundle", root=ROOT)
        cls.engine = InferenceEngine(root / "bundle", use_kv_cache=False)
        cls.special = cls.engine.manifest["tokenizer"]["special_token_ids"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def score(self, prompt, context_length=128):
        return prompt_nll(
            self.engine.model, self.engine.tokenizer, prompt, special_ids=self.special, context_length=context_length
        )

    def test_mean_nll_of_prompt_tokens_after_bos(self):
        ids = self.engine.tokenizer.encode("Hà Nội là thủ đô", add_special_tokens=False).ids
        x = torch.tensor([[self.special["<bos>"], *ids]])
        with torch.no_grad():
            log_probs = torch.log_softmax(self.engine.model(x)[0].float(), -1)
        expected = -sum(float(log_probs[i, token]) for i, token in enumerate(ids)) / len(ids)
        result = self.score("Hà Nội là thủ đô")
        self.assertAlmostEqual(result["mean_nll"], expected, places=5)
        self.assertEqual((result["tokens"], result["truncated"]), (len(ids), False))

    def test_trailing_spaces_empty_prompts_and_truncation(self):
        self.assertEqual(self.score("Hà Nội là   "), self.score("Hà Nội là"))
        self.assertIsNone(self.score("   "))
        long = self.score(" ".join(["Hà Nội là thủ đô của Việt Nam."] * 20), context_length=32)
        self.assertEqual((long["tokens"], long["truncated"]), (31, True))

    def test_engine_without_thresholds_gives_no_verdict(self):
        self.assertIsNone(self.engine.prompt_thresholds)
        self.assertIsNone(self.engine.check_prompt("Hà Nội là"))
        self.engine.prompt_thresholds = ENTRY
        try:
            check = self.engine.check_prompt("Hà Nội là")
        finally:
            self.engine.prompt_thresholds = None
        self.assertEqual(check["mean_nll"], self.score("Hà Nội là")["mean_nll"])
        self.assertEqual(check["threshold"], ENTRY["thresholds"][bucket_index(check["tokens"])])
        with self.assertRaises(ValueError):
            self.engine.check_prompt("x" * 8001)


class JudgeTests(unittest.TestCase):
    def test_buckets_cover_every_length(self):
        self.assertEqual(
            [bucket_index(n) for n in (1, 3, 4, 6, 7, 12, 13, 24, 25, 500)], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        )
        with self.assertRaises(ValueError):
            bucket_index(0)

    def test_threshold_and_letter_rule(self):
        calm = judge({"tokens": 3, "mean_nll": 7.4, "truncated": False}, ENTRY, "Hà Nội là")
        self.assertEqual((calm["out_of_domain"], calm["reasons"], calm["threshold"]), (False, [], 7.5))
        self.assertEqual(warning_text(calm), "")
        odd = judge({"tokens": 8, "mean_nll": 6.5, "truncated": False}, ENTRY, "Mai đi cà phê không bạn ơi")
        self.assertEqual(odd["reasons"], ["surprising"])
        self.assertIn("6.50 > 6.00", warning_text(odd))
        english = judge({"tokens": 8, "mean_nll": 4.0, "truncated": False}, ENTRY, "The weather today is nice")
        self.assertEqual(english["reasons"], ["no_vietnamese_letters"])
        self.assertIn("không có chữ tiếng Việt có dấu", warning_text(english))
        self.assertIsNone(judge(None, ENTRY, ""))
        self.assertIsNone(judge({"tokens": 3, "mean_nll": 1.0, "truncated": False}, None, "Hà Nội là"))
        self.assertEqual(warning_text(None), "")

    def test_vietnamese_letters(self):
        for prompt in ("The weather today is nice", "hom nay troi dep", "def tinh_tong(a, b): return a"):
            self.assertTrue(lacks_vietnamese_letters(prompt), prompt)
        for prompt in (
            "Hà Nội là",
            "Google LLC",
            "AI là gì",
            "Năm 1945",
            "Python 3 và",
            "Gaius Julius Caesar",
            "Kristen Stewart (sinh",
            "John Cenatiempo trong vai",
        ):
            self.assertFalse(lacks_vietnamese_letters(prompt), prompt)


class ThresholdFileTests(unittest.TestCase):
    def test_shipped_thresholds_match_the_buckets(self):
        models = load_thresholds()
        self.assertTrue(THRESHOLDS.is_file())
        for weights, entry in models.items():
            with self.subTest(bundle=entry["bundle"]):
                self.assertEqual(len(weights), 64)
                self.assertEqual(len(entry["thresholds"]), len(BUCKETS))
                self.assertTrue(0.5 <= entry["quantile"] < 1)

    def test_other_buckets_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "thresholds.json"
            path.write_text(json.dumps({"buckets": [[1, 5], [6, None]], "models": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_thresholds(path)
            self.assertEqual(load_thresholds(Path(folder) / "missing.json"), {})


class CalibrationTests(unittest.TestCase):
    def test_prompts_come_from_two_paragraphs(self):
        article = {"id": "42", "text": "Hà Nội là thủ đô của Việt Nam.\n\nThành phố có nhiều hồ.\nPhố cổ có 36 phố."}
        rows = article_prompts(article)
        self.assertEqual(rows, article_prompts(article))
        self.assertEqual({kind for kind, _, _ in rows}, {"opening", "later"})
        self.assertIn(("opening", 3, "Hà Nội là"), rows)
        self.assertTrue(all(len(prompt.split()) == words for _, words, prompt in rows))

    def test_upper_quantile(self):
        values = list(range(1, 101))
        self.assertEqual(upper_quantile(values, 0.95), 95)
        self.assertEqual(upper_quantile([3.0], 0.95), 3.0)


if __name__ == "__main__":
    unittest.main()

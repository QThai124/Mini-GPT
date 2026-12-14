"""The next-token view uses the exact distribution generation samples from."""

from dataclasses import asdict, replace
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from evaluate.generation import GenerationConfig, generate
from evaluate.next_token import format_distribution, next_token_distribution, next_token_probabilities
from evaluate.utf8 import byte_level_tokens
from inference.engine import InferenceEngine
from scripts.export_model import export_model
from train.checkpoint import save_checkpoint
from train.common import create_model, data_provenance

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("outputs/v2-grouped/manifest.json")

GUI = GenerationConfig(
    max_new_tokens=48,
    temperature=0.8,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.15,
    no_repeat_ngram_size=3,
    valid_utf8=True,
    context_length=32,
    heal_trailing_space=True,
)
CONFIGS = {
    "gui": GUI,
    "gui-cache": replace(GUI, use_kv_cache=True),
    "raw": GenerationConfig(context_length=32),
    "greedy-raw": GenerationConfig(context_length=32, greedy=True),
    "generated-scope": replace(GUI, repetition_scope="generated", repetition_penalty=1.5),
    "hot": GenerationConfig(context_length=32, temperature=1.7, top_k=5),
    "short-budget": replace(GUI, max_new_tokens=1, top_k=0, top_p=1.0),
    # One processing step each, over the full vocabulary, so every step changes
    # probabilities that are not already zero.
    "penalty-only": GenerationConfig(context_length=32, repetition_penalty=1.3),
    "penalty-generated-only": GenerationConfig(context_length=32, repetition_penalty=1.3, repetition_scope="generated"),
    "ngram-only": GenerationConfig(context_length=32, no_repeat_ngram_size=2),
    "utf8-one-token": GenerationConfig(context_length=32, valid_utf8=True, max_new_tokens=1),
    "heal-only": GenerationConfig(context_length=32, heal_trailing_space=True),
    # Subject contrast changes the first tokens of "<subject> là" prompts only.
    "contrast": replace(GUI, subject_contrast=1.0),
    "contrast-cache": replace(GUI, subject_contrast=1.0, use_kv_cache=True),
    "contrast-only": GenerationConfig(context_length=32, subject_contrast=1.0),
}
PROMPTS = ["Hà Nội là", "Hà Nội là ", "Sông Hồng là con sông con sông con sông", "Ngày xửa ngày xưa,", ""]


class NextTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)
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
        model = create_model(config).eval()
        with torch.no_grad():  # sharper logits than the tiny initial scale, so filters matter
            model.lm_head.weight.mul_(8)
        save_checkpoint(
            root / "model.pt",
            {
                "model": model.state_dict(),
                "model_config": config,
                "provenance": data_provenance(ROOT, MANIFEST),
                "state": {"step": 1},
            },
        )
        export_model(root / "model.pt", MANIFEST, root / "bundle", root=ROOT)
        cls.engine = InferenceEngine(root / "bundle", use_kv_cache=False)
        cls.model, cls.tokenizer = cls.engine.model, cls.engine.tokenizer
        cls.special = cls.engine.manifest["tokenizer"]["special_token_ids"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def probabilities(self, prompt, config):
        return next_token_probabilities(self.model, self.tokenizer, prompt, config, special_ids=self.special)

    def first_token(self, prompt, config):
        # Keep max_new_tokens (it sets the UTF-8 budget of the first step) but
        # stop once the first token is in; generation only cancels on a whole character.
        calls = []

        def is_set():
            calls.append(1)
            return len(calls) > 1

        result = generate(
            self.model,
            self.tokenizer,
            prompt,
            config,
            special_ids=self.special,
            cancel_event=SimpleNamespace(is_set=is_set),
        )
        return result["new_token_ids"][0] if result["new_token_ids"] else self.special["<eos>"]

    def test_probabilities_sum_to_one_and_respect_masks(self):
        raw_bytes = byte_level_tokens(self.tokenizer)
        for name, config in CONFIGS.items():
            for prompt in PROMPTS:
                with self.subTest(config=name, prompt=prompt):
                    result = self.probabilities(prompt, config)
                    for key in ("raw", "processed"):
                        self.assertAlmostEqual(float(result[key].double().sum()), 1.0, places=5)
                        self.assertTrue(bool((result[key] >= 0).all()))
                    processed = result["processed"]
                    self.assertEqual(float(processed[self.special["<bos>"]]), 0.0)
                    self.assertEqual(float(processed[self.special["<pad>"]]), 0.0)
                    if config.top_k:
                        self.assertLessEqual(int((processed > 0).sum()), config.top_k)
                    if result["healed_ascii_spaces"]:
                        for token in torch.nonzero(processed).flatten().tolist():
                            self.assertTrue(raw_bytes[token].startswith(b" ") or token == self.special["<eos>"])

    def test_top_choice_matches_greedy_generation(self):
        for name, config in CONFIGS.items():
            greedy = replace(config, greedy=True)
            for prompt in PROMPTS:
                with self.subTest(config=name, prompt=prompt):
                    result = self.probabilities(prompt, greedy)
                    self.assertEqual(result["greedy_token"], self.first_token(prompt, greedy))
                    self.assertEqual(result["greedy_token"], int(result["processed"].argmax()))
                    summary = next_token_distribution(
                        self.model, self.tokenizer, prompt, greedy, special_ids=self.special, top=5
                    )
                    self.assertTrue(summary["tokens"][0]["greedy_choice"])
                    self.assertEqual(summary["tokens"][0]["token_id"], result["greedy_token"])
                    self.assertEqual(summary["tokens"][0]["processed_rank"], 1)

    def test_processed_vector_is_the_one_generation_samples_from(self):
        original = torch.multinomial
        for name, config in CONFIGS.items():
            sampled = replace(config, greedy=False)
            for prompt in PROMPTS:
                with self.subTest(config=name, prompt=prompt):
                    captured = []

                    def recording(probabilities, *args, **kwargs):
                        captured.append(probabilities.detach().clone())
                        return original(probabilities, *args, **kwargs)

                    with mock.patch.object(torch, "multinomial", recording):
                        self.first_token(prompt, sampled)
                    expected = self.probabilities(prompt, sampled)["processed"]
                    self.assertTrue(torch.equal(captured[0], expected))

    def test_each_processing_step_changes_the_distribution(self):
        # Guards against a fixture where the steps above never matter.
        raw = self.probabilities("Sông Hồng là con sông con sông con sông", CONFIGS["raw"])["processed"]
        for name in ("penalty-only", "ngram-only", "utf8-one-token", "contrast-only"):
            with self.subTest(config=name):
                changed = self.probabilities("Sông Hồng là con sông con sông con sông", CONFIGS[name])["processed"]
                self.assertFalse(torch.equal(raw, changed))
        # Nothing is generated before the first token, so this scope penalises nothing yet.
        unpenalized = self.probabilities("Sông Hồng là con sông con sông con sông", CONFIGS["penalty-generated-only"])[
            "processed"
        ]
        self.assertTrue(torch.equal(raw, unpenalized))
        plain = self.probabilities("Hà Nội là ", CONFIGS["raw"])["processed"]
        healed = self.probabilities("Hà Nội là ", CONFIGS["heal-only"])["processed"]
        self.assertFalse(torch.equal(plain, healed))
        support = int((self.probabilities("Hà Nội là", GUI)["processed"] > 0).sum())
        self.assertTrue(1 < support <= GUI.top_k, support)

    def test_sampling_draws_from_the_processed_distribution(self):
        # Same seed, same draw: generate samples from exactly these probabilities.
        for name in ("gui", "raw", "hot", "generated-scope"):
            for prompt in PROMPTS[:3]:
                processed = self.probabilities(prompt, CONFIGS[name])["processed"]
                for seed in range(12):
                    with self.subTest(config=name, prompt=prompt, seed=seed):
                        config = replace(CONFIGS[name], seed=seed)
                        generator = torch.Generator().manual_seed(seed)
                        expected = int(torch.multinomial(processed, 1, generator=generator))
                        self.assertEqual(self.first_token(prompt, config), expected)

    def test_raw_probabilities_match_direct_forward(self):
        bos = self.special["<bos>"]
        long_prompt = " ".join(["Hà Nội là thủ đô của Việt Nam."] * 12)
        for prompt in ("Hà Nội là", long_prompt):
            ids = [bos, *self.tokenizer.encode(prompt, add_special_tokens=False).ids]
            with torch.no_grad():
                logits = self.model(torch.tensor([ids[-32:]]))[0, -1].float()
            result = self.probabilities(prompt, CONFIGS["raw"])
            torch.testing.assert_close(result["raw"], torch.softmax(logits, -1), rtol=0, atol=0)
            torch.testing.assert_close(result["processed"][[bos, self.special["<pad>"]]], torch.zeros(2))
            self.assertEqual(result["context_tokens"], min(32, len(ids)))
            self.assertEqual(result["context_truncated"], len(ids) > 32)
        cached = self.probabilities("Hà Nội là", replace(CONFIGS["raw"], use_kv_cache=True))
        torch.testing.assert_close(cached["raw"], self.probabilities("Hà Nội là", CONFIGS["raw"])["raw"])

    def test_summary_reports_entropy_ranks_and_removed_mass(self):
        config = CONFIGS["gui"]
        full = self.probabilities("Hà Nội là", config)
        summary = next_token_distribution(
            self.model, self.tokenizer, "Hà Nội là", config, special_ids=self.special, top=10
        )
        raw = full["raw"].double()
        positive = raw[raw > 0]  # 0·log 0 = 0
        self.assertAlmostEqual(summary["raw_entropy_nats"], float(-(positive * positive.log()).sum()), places=6)
        self.assertLessEqual(summary["processed_entropy_nats"], math.log(config.top_k) + 1e-9)
        self.assertAlmostEqual(summary["raw_mass_removed"], float(raw[full["processed"] == 0].sum()), places=6)
        self.assertEqual(summary["processed_support"], int((full["processed"] > 0).sum()))
        top_raw = set(torch.topk(full["raw"], 10).indices.tolist())
        self.assertTrue(top_raw <= {row["token_id"] for row in summary["tokens"]})
        for row in summary["tokens"]:
            self.assertAlmostEqual(row["raw_probability"], float(full["raw"][row["token_id"]]), places=7)
            self.assertEqual(row["raw_rank"], 1 + int((full["raw"] > full["raw"][row["token_id"]]).sum()))
            self.assertEqual(row["processed_rank"] is None, row["processed_probability"] == 0)
        self.assertIn("Entropy", format_distribution(summary))

    def test_engine_uses_demo_defaults_and_limits(self):
        result = self.engine.next_token_distribution("Hà Nội là ")
        self.assertEqual(result["config"], asdict(self.engine.default_settings()))
        self.assertEqual(result["healed_ascii_spaces"], 1)
        self.assertEqual(result["weights_sha256"], self.engine.info["files"]["model.pt"])
        for top in (0, 101, True):
            with self.assertRaisesRegex(ValueError, "top"):
                self.engine.next_token_distribution("Hà Nội là", top=top)
        with self.assertRaisesRegex(ValueError, "8000"):
            self.engine.next_token_distribution("x" * 8001)


if __name__ == "__main__":
    unittest.main()

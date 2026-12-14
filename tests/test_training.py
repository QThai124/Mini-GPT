"""Numerical regressions for token weighting, checkpoints and sampling."""

import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.utils.data import Dataset

from data.next_token_loader import build_dataloader
from evaluate.generation import GenerationConfig, filter_logits, generate, repetition_logits
from evaluate.utf8 import UTF8Constraint
from evaluate.metrics import evaluate, token_loss
from models import LSTMConfig, LSTMLanguageModel
from train.checkpoint import load_checkpoint, save_checkpoint
from train.common import seed_everything
from train.trainer import TrainConfig, train_model


class TinyDataset(Dataset):
    context_length = 4
    ignore_index = -100
    special_token_ids = {"<bos>": 0, "<eos>": 1, "<pad>": 2}

    def __init__(self, split="train", count=7):
        self.split = split
        self.samples = []
        for i in range(count):
            length = i % 4 + 1
            self.samples.append(
                {
                    "input_ids": torch.tensor([0] + [3 + i % 3] * (length - 1)),
                    "targets": torch.tensor([3 + i % 3] * (length - 1) + [1]),
                }
            )
        self.target_count = sum(len(sample["targets"]) for sample in self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(7)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = TinyDataset()
        self.val = build_dataloader(TinyDataset("val"), 3)

    def test_resume_matches_uninterrupted_training_with_dropout(self):
        config = TrainConfig(
            epochs=3,
            batch_size=2,
            grad_accumulation=2,
            warmup_steps=1,
            seed=7,
            device="cpu",
            eval_every=2,
            checkpoint_every=2,
        )
        original = LSTMLanguageModel(
            LSTMConfig(vocab_size=8, embedding_dim=8, hidden_size=12, num_layers=2, dropout=0.2)
        )
        uninterrupted, interrupted = copy.deepcopy(original), copy.deepcopy(original)
        seed_everything(9)
        full = train_model(uninterrupted, self.data, self.val, config, self.root / "full", {"data": "fixture"}, {})
        seed_everything(9)
        pause = train_model(
            interrupted, self.data, self.val, config, self.root / "resume", {"data": "fixture"}, {}, stop_after_steps=3
        )
        self.assertEqual(pause["status"], "paused")
        # Perturb every relevant RNG to prove restoration comes from checkpoint.
        seed_everything(888)
        resumed = train_model(
            interrupted,
            self.data,
            self.val,
            config,
            self.root / "resume",
            {"data": "fixture"},
            {},
            resume=self.root / "resume/last.pt",
        )
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(full["state"]["tokens_seen"], resumed["state"]["tokens_seen"])
        for name, value in uninterrupted.state_dict().items():
            torch.testing.assert_close(value, interrupted.state_dict()[name], rtol=0, atol=0)
        first = load_checkpoint(self.root / "full/last.pt")
        second = load_checkpoint(self.root / "resume/last.pt")
        for key, record in first["optimizer"]["state"].items():
            for name, value in record.items():
                torch.testing.assert_close(value, second["optimizer"]["state"][key][name], rtol=0, atol=0)
        self.assertEqual(first["schedule"], second["schedule"])
        first_events = [json.loads(line) for line in (self.root / "full/metrics.jsonl").read_text().splitlines()]
        second_events = [json.loads(line) for line in (self.root / "resume/metrics.jsonl").read_text().splitlines()]
        self.assertEqual([x["train"] for x in first_events], [x["train"] for x in second_events])

    def test_accumulation_matches_combined_batch_with_partial_microbatch(self):
        data = TinyDataset(count=5)
        model = nn.Sequential(nn.Embedding(8, 6), nn.Linear(6, 8))
        combined, accumulated = copy.deepcopy(model), copy.deepcopy(model)
        for name, candidate, batch, accumulation in (("combined", combined, 5, 1), ("accumulated", accumulated, 2, 3)):
            config = TrainConfig(
                epochs=1, batch_size=batch, grad_accumulation=accumulation, seed=7, device="cpu", warmup_steps=0
            )
            train_model(candidate, data, self.val, config, self.root / name, {}, {})
        for a, b in zip(combined.parameters(), accumulated.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)

    def test_resume_refuses_different_provenance(self):
        config = TrainConfig(epochs=1, batch_size=2, device="cpu")
        model = nn.Sequential(nn.Embedding(8, 6), nn.Linear(6, 8))
        train_model(model, self.data, self.val, config, self.root / "run", {"hash": "old"}, {}, stop_after_steps=1)
        with self.assertRaisesRegex(ValueError, "provenance"):
            train_model(
                model,
                self.data,
                self.val,
                config,
                self.root / "run",
                {"hash": "new"},
                {},
                resume=self.root / "run/last.pt",
            )

    def test_resume_refuses_changed_backend_and_legacy_metadata(self):
        config = TrainConfig(epochs=2, batch_size=2, device="cpu")
        model = nn.Sequential(nn.Embedding(8, 6), nn.Linear(6, 8))
        checkpoint = self.root / "run/last.pt"
        train_model(model, self.data, self.val, config, checkpoint.parent, {}, {}, stop_after_steps=1)
        original = load_checkpoint(checkpoint)
        changed = copy.deepcopy(original)
        changed["runtime"]["cudnn_enabled"] = not changed["runtime"]["cudnn_enabled"]
        save_checkpoint(checkpoint, changed)
        with self.assertRaisesRegex(ValueError, "runtime differs.*cudnn_enabled"):
            train_model(model, self.data, self.val, config, checkpoint.parent, {}, {}, resume=checkpoint)
        original["format_version"] = 1
        save_checkpoint(checkpoint, original)
        with self.assertRaisesRegex(ValueError, "Legacy checkpoint"):
            train_model(model, self.data, self.val, config, checkpoint.parent, {}, {}, resume=checkpoint)

    def test_resume_preserves_incomplete_or_older_logs(self):
        config = TrainConfig(epochs=2, batch_size=2, device="cpu")
        model = nn.Sequential(nn.Embedding(8, 6), nn.Linear(6, 8))
        directory = self.root / "run"
        train_model(model, self.data, self.val, config, directory, {}, {}, stop_after_steps=2)
        path = directory / "metrics.jsonl"
        original = path.read_bytes()
        for raw, message in (
            (original + b'{"step":', "Incomplete metrics"),
            (original.splitlines()[0] + b"\n", "Logs end before"),
        ):
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, message):
                train_model(model, self.data, self.val, config, directory, {}, {}, resume=directory / "last.pt")
            self.assertEqual(path.read_bytes(), raw)

    def test_loss_ignores_padding_and_evaluation_weights_tokens(self):
        logits = torch.tensor([[[0.0, 1.0, 2.0], [100.0, -100.0, 0.0]]])
        nll, count = token_loss(logits, torch.tensor([[2, -100]]))
        self.assertEqual(count, 1)
        self.assertAlmostEqual(nll.item(), math.log(1 + math.exp(1) + math.exp(2)) - 2, places=6)
        model = nn.Sequential(nn.Embedding(8, 6), nn.Linear(6, 8)).train()
        dataset = TinyDataset("val")
        results = [
            evaluate(model, build_dataloader(dataset, batch), expected_targets=dataset.target_count)
            for batch in (1, 3, 7)
        ]
        self.assertTrue(model.training)
        for result in results[1:]:
            self.assertAlmostEqual(result["mean_nll"], results[0]["mean_nll"], places=6)
            self.assertEqual(result["n_scored_tokens"], dataset.target_count)
        with self.assertRaisesRegex(ValueError, "manifest requires"):
            evaluate(model, build_dataloader(dataset, 3), expected_targets=999)
        with self.assertRaisesRegex(ValueError, "No scored"):
            token_loss(torch.zeros(1, 1, 8), torch.tensor([[-100]]))


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[3 + "abc".index(char) for char in text])

    def decode(self, ids):
        return "".join("abc"[token - 3] for token in ids)


class ConstantModel(nn.Module):
    config = SimpleNamespace(context_length=4)

    def __init__(self, eos=False):
        super().__init__()
        self.eos = eos
        self.lengths = []

    def forward(self, x):
        self.lengths.append(x.shape[1])
        values = torch.tensor([100.0, 90.0 if self.eos else -100.0, 99.0, 5.0, 4.0, 3.0], device=x.device)
        return values.expand(*x.shape, 6).clone()


class SamplingTests(unittest.TestCase):
    def test_repetition_penalty_handles_sign_and_ngram_blocking(self):
        values = repetition_logits(
            torch.tensor([2.0, -2.0, 3.0, 4.0]), [0, 1], GenerationConfig(repetition_penalty=2.0)
        )
        torch.testing.assert_close(values, torch.tensor([1.0, -4.0, 3.0, 4.0]))
        values = repetition_logits(torch.zeros(8), [3, 4, 5, 3, 4], GenerationConfig(no_repeat_ngram_size=3))
        self.assertFalse(torch.isfinite(values[5]))
        self.assertTrue(torch.isfinite(values[6]))

    def test_ngram_generation_does_not_repeat_and_restores_model_mode(self):
        model = ConstantModel().train()
        result = generate(
            model,
            FakeTokenizer(),
            "a",
            GenerationConfig(greedy=True, max_new_tokens=12, context_length=4, no_repeat_ngram_size=2),
            special_ids={"<bos>": 0, "<eos>": 1, "<pad>": 2},
        )
        tokens = [3, *result["new_token_ids"]]
        bigrams = list(zip(tokens, tokens[1:]))
        self.assertEqual(len(bigrams), len(set(bigrams)))
        self.assertTrue(model.training)

    def test_utf8_constraint_rejects_invalid_and_unfinished_sequences(self):
        from data.vi_tokenizer import load_text_tokenizer

        tokenizer = load_text_tokenizer(
            Path(__file__).resolve().parents[1] / "outputs/v2-grouped/tokenizer/tokenizer.json"
        )
        constraint = UTF8Constraint(tokenizer)
        index = {raw: token for token, raw in enumerate(constraint.tokens)}
        first = index[b"\xe1"]
        self.assertTrue(constraint.allowed()[first])
        self.assertFalse(constraint.allowed(final=True)[first])
        self.assertFalse(constraint.allowed()[index[b"\x80"]])
        constraint.accept(first)
        self.assertFalse(constraint.complete)
        self.assertFalse(constraint.allowed()[index[b"a"]])
        constraint.accept(index[b"\xbb"])
        self.assertTrue(constraint.allowed(final=True)[index[b"\x87"]])
        constraint.accept(index[b"\x87"])
        self.assertTrue(constraint.complete)

    def test_generated_scope_penalizes_only_new_tokens(self):
        special = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
        settings = dict(greedy=True, context_length=4, max_new_tokens=3, repetition_penalty=2.0)
        # Logits a=5, b=4, c=3. A penalized prompt token "a" drops to 2.5.
        whole = generate(ConstantModel(), FakeTokenizer(), "a", GenerationConfig(**settings), special_ids=special)
        self.assertEqual(whole["config"]["repetition_scope"], "sequence")
        self.assertEqual(whole["continuation"], "bca")
        new = generate(
            ConstantModel(),
            FakeTokenizer(),
            "a",
            GenerationConfig(**settings, repetition_scope="generated"),
            special_ids=special,
        )
        self.assertEqual(new["continuation"], "abc")
        self.assertEqual(new["config"]["repetition_scope"], "generated")
        values = repetition_logits(
            torch.tensor([2.0, -2.0, 3.0, 4.0]), [0, 1], GenerationConfig(repetition_penalty=2.0), penalized=[]
        )
        torch.testing.assert_close(values, torch.tensor([2.0, -2.0, 3.0, 4.0]))

    def test_generated_scope_keeps_prompt_ngram_ban(self):
        special = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
        config = GenerationConfig(
            greedy=True, context_length=4, max_new_tokens=1, no_repeat_ngram_size=2, repetition_scope="generated"
        )
        result = generate(ConstantModel(), FakeTokenizer(), "aa", config, special_ids=special)
        self.assertEqual(result["continuation"], "b")
        for value in ("prompt", "", None, 1):
            with self.assertRaises(ValueError):
                GenerationConfig(repetition_scope=value)

    def test_sampling_settings_reject_nonfinite_penalty(self):
        for value in (0.9, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                GenerationConfig(repetition_penalty=value)
        with self.assertRaises(ValueError):
            GenerationConfig(no_repeat_ngram_size=-1)

    def test_nucleus_keeps_first_token_crossing_threshold(self):
        logits = torch.tensor([0.6, 0.3, 0.1]).log()
        values = filter_logits(logits, GenerationConfig(top_p=0.7))
        self.assertEqual(torch.isfinite(values).tolist(), [True, True, False])
        values = filter_logits(logits, GenerationConfig(top_p=0.01))
        self.assertEqual(torch.isfinite(values).tolist(), [True, False, False])
        values = filter_logits(torch.zeros(4), GenerationConfig(top_k=1))
        self.assertEqual(int(torch.isfinite(values).sum()), 1)

    def test_generation_stops_at_eos_and_masks_bos_pad(self):
        special = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
        model = ConstantModel(eos=True).train()
        result = generate(
            model, FakeTokenizer(), "", GenerationConfig(greedy=True, context_length=4), special_ids=special
        )
        self.assertEqual(result["stop"], "eos")
        self.assertEqual(result["new_token_ids"], [])
        self.assertTrue(model.training)
        model = ConstantModel().train()
        result = generate(
            model,
            FakeTokenizer(),
            "abcabc",
            GenerationConfig(greedy=True, context_length=4, max_new_tokens=3),
            special_ids=special,
        )
        self.assertEqual(result["continuation"], "aaa")
        self.assertEqual(result["text"], "abcabcaaa")
        self.assertTrue(all(length <= 4 for length in model.lengths))

    def test_sampling_is_reproducible_without_consuming_global_rng(self):
        special = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
        model = ConstantModel()
        config = GenerationConfig(context_length=4, max_new_tokens=12, seed=19)
        state = torch.get_rng_state().clone()
        first = generate(model, FakeTokenizer(), "abc", config, special_ids=special)
        second = generate(model, FakeTokenizer(), "abc", config, special_ids=special)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()

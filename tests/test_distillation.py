"""Teacher soft targets: the loss, the frozen teachers and exact resume."""

import copy
import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from data.next_token_loader import build_dataloader
from models import GPTConfig, GPTLanguageModel
from train.checkpoint import save_checkpoint
from train.common import file_hash, seed_everything
from train.distillation import load_teachers, soft_target_loss, teacher_probabilities, validate
from train.trainer import TrainConfig, train_model

MODEL = {
    "model_type": "gpt",
    "vocab_size": 12,
    "context_length": 6,
    "n_layer": 1,
    "n_head": 2,
    "n_embd": 16,
    "dropout": 0.1,
    "pad_token_id": 2,
}


def new_model(seed):
    torch.manual_seed(seed)
    return GPTLanguageModel(GPTConfig(**{k: v for k, v in MODEL.items() if k != "model_type"}))


class Windows(Dataset):
    context_length = 6
    ignore_index = -100
    special_token_ids = {"<bos>": 0, "<eos>": 1, "<pad>": 2}

    def __init__(self, split="train", count=11):
        self.split = split
        generator = torch.Generator().manual_seed(3 if split == "train" else 4)
        self.samples = []
        for index in range(count):
            body = torch.randint(3, 12, (index % 6 + 1,), generator=generator)
            self.samples.append(
                {
                    "input_ids": torch.cat([torch.tensor([0]), body[:-1]]) if len(body) > 1 else torch.tensor([0]),
                    "targets": body if len(body) > 1 else torch.tensor([1]),
                }
            )
        self.target_count = sum(len(sample["targets"]) for sample in self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class DistillationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.teachers = [new_model(seed).eval() for seed in (11, 12)]
        self.x = torch.tensor([[0, 5, 6, 7], [0, 8, 2, 2]])
        self.y = torch.tensor([[5, 6, 7, 1], [8, 1, -100, -100]])

    def test_mixture_is_the_mean_of_probabilities(self):
        mixture = teacher_probabilities(self.teachers, self.x)
        manual = sum(F.softmax(teacher(self.x), dim=-1) for teacher in self.teachers) / 2
        torch.testing.assert_close(mixture, manual)
        torch.testing.assert_close(mixture.sum(-1), torch.ones(2, 4))
        geometric = F.softmax(sum(teacher(self.x) for teacher in self.teachers) / 2, dim=-1)
        self.assertFalse(torch.allclose(mixture, geometric, atol=1e-4))
        self.teachers[0].train()
        with self.assertRaises(ValueError):
            teacher_probabilities(self.teachers, self.x)

    def test_loss_value_padding_and_gradient(self):
        student = new_model(21)
        logits = student(self.x)
        mixture = teacher_probabilities(self.teachers, self.x)
        loss = soft_target_loss(logits, mixture, self.y)
        keep = self.y != -100
        manual = -(mixture[keep] * F.log_softmax(logits[keep], dim=-1)).sum()
        torch.testing.assert_close(loss, manual)
        changed = mixture.clone()
        changed[~keep] = 1.0 / 12  # padded positions carry no loss
        torch.testing.assert_close(soft_target_loss(logits, changed, self.y), loss)
        # A student equal to a single teacher is at the minimum of the soft loss.
        twin = copy.deepcopy(self.teachers[0]).eval()
        for parameter in twin.parameters():
            parameter.requires_grad_(True)
        own = teacher_probabilities(self.teachers[:1], self.x)
        soft_target_loss(twin(self.x), own, self.y).backward()
        self.assertLess(max(p.grad.abs().max().item() for p in twin.parameters() if p.grad is not None), 1e-5)
        # Temperature: the factor T^2 and the softened distributions.
        warm = teacher_probabilities(self.teachers, self.x, 2.0)
        expected = -(warm[keep] * F.log_softmax(logits[keep] / 2.0, dim=-1)).sum() * 4.0
        torch.testing.assert_close(soft_target_loss(logits, warm, self.y, 2.0), expected)

    def test_settings_and_teacher_files_are_checked(self):
        self.assertEqual(validate({"weight": 0.5}), (0.5, 1.0))
        for bad in ({"weight": 0}, {"weight": 1.5}, {"weight": 0.5, "temperature": 0}, {"weight": True}, {}):
            with self.assertRaises(ValueError):
                validate(bad)
        path = self.root / "teacher.pt"
        save_checkpoint(
            path,
            {
                "model": self.teachers[0].state_dict(),
                "model_config": MODEL,
                "provenance": {"tokenizer_sha256": "tok"},
                "state": {"step": 1},
            },
        )
        loaded = load_teachers([path], [file_hash(path)], "tok", MODEL)
        self.assertFalse(loaded[0].training)
        self.assertTrue(all(not p.requires_grad for p in loaded[0].parameters()))
        torch.testing.assert_close(loaded[0](self.x), self.teachers[0](self.x))
        with self.assertRaisesRegex(ValueError, "hash"):
            load_teachers([path], ["0" * 64], "tok", MODEL)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            load_teachers([path], [file_hash(path)], "other", MODEL)
        with self.assertRaisesRegex(ValueError, "context"):
            load_teachers([path], [file_hash(path)], "tok", {**MODEL, "context_length": 8})
        with self.assertRaises(ValueError):
            load_teachers([], [], "tok", MODEL)

    def train(self, name, model, *, teachers=None, weight=0.0, stop=None, resume=None, seed=9):
        config = TrainConfig(
            epochs=3, batch_size=3, warmup_steps=1, seed=7, device="cpu", eval_every=2, checkpoint_every=2
        )
        provenance = {"data": "fixture", **({"distillation": weight} if teachers else {})}
        seed_everything(seed)
        return train_model(
            model,
            Windows(),
            build_dataloader(Windows("val", 5), 3),
            config,
            self.root / name,
            provenance,
            MODEL,
            teachers=teachers,
            distillation_weight=weight,
            stop_after_steps=stop,
            resume=resume,
        )

    def test_training_uses_the_teachers_and_resumes_exactly(self):
        original = new_model(31)
        plain, distilled, paused = (copy.deepcopy(original) for _ in range(3))
        self.train("plain", plain)
        full = self.train("full", distilled, teachers=self.teachers, weight=0.5)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(plain.parameters(), distilled.parameters())))
        self.assertTrue(all(not t.training for t in self.teachers))
        before = [p.clone() for t in self.teachers for p in t.parameters()]
        pause = self.train("resume", paused, teachers=self.teachers, weight=0.5, stop=5)
        self.assertEqual(pause["status"], "paused")
        resumed = self.train(
            "resume", paused, teachers=self.teachers, weight=0.5, resume=self.root / "resume/last.pt", seed=888
        )
        self.assertEqual(resumed["status"], "completed")
        for a, b in zip(distilled.parameters(), paused.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for a, b in zip(before, (p for t in self.teachers for p in t.parameters())):
            self.assertTrue(torch.equal(a, b))  # teachers are never updated
        import json

        events = [json.loads(line) for line in (self.root / "full/metrics.jsonl").read_text().splitlines()]
        self.assertTrue(all(math.isfinite(e["distillation"]["mean_soft_loss"]) for e in events))
        self.assertEqual(full["state"]["tokens_seen"], 3 * Windows().target_count)
        with self.assertRaises(ValueError):  # a resume without the teachers is another experiment
            self.train("resume", paused, resume=self.root / "resume/last.pt")

    def test_teachers_and_weight_go_together(self):
        with self.assertRaises(ValueError):
            self.train("a", new_model(1), teachers=self.teachers, weight=0.0)
        with self.assertRaises(ValueError):
            self.train("b", new_model(1), weight=0.5)


if __name__ == "__main__":
    unittest.main()

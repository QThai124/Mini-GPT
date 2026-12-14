import hashlib
import importlib
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PASSAGE = ROOT / "experiments" / "passage-following"
REFERENCE = ROOT / "experiments" / "reference-v8"

# SHA-256 that the gpt-wiki-v5 bundle (bundle.json, source.mix) records for the code of its second step.
RECORDED = {
    "round4/tools/train_soft_prompt.py": "c8498a8bb5006854920aa7bcaa9546e383a41150a89e36a0430feb68db55b296",
    "round4/tools/soft_prompt_loss.py": "27780cc0ebc9871a1957ac8106aeddc1740aa9d55e73bacfcbe1f58e0108cf04",
    "tools/passage_data.py": "19a76291815da776f20027467b653a1087e86595fcb21b5bd18eb560403189fd",
    "round3/tools/prompt_only_data.py": "6e87d0b3fe96fba76b1d658ff4dd7081af54ee2af3314a65a23c2ed3b1494344",
}


class ExperimentSourcesTest(unittest.TestCase):
    def test_training_code_has_the_recorded_bytes(self):
        for name, expected in RECORDED.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((PASSAGE / name).read_bytes()).hexdigest(), expected)

    def test_modules_import_with_the_documented_path(self):
        folders = [PASSAGE / "tools", PASSAGE / "round3" / "tools", PASSAGE / "round4" / "tools", REFERENCE]
        sys.path[:0] = [str(folder) for folder in folders]
        try:
            for module in (
                "passage_data",
                "build_passage_v2",
                "build_offprobe",
                "build_elsewhere",
                "prompt_only_data",
                "base_sentences",
                "soft_prompt_loss",
                "train_soft_prompt",
                "prepare_reference_corpus_lead",
                "build_deep",
            ):
                with self.subTest(module=module):
                    importlib.import_module(module)
        finally:
            del sys.path[: len(folders)]

    def test_prompt_only_positions_take_the_teacher_alone(self):
        sys.path.insert(0, str(PASSAGE / "round4" / "tools"))
        try:
            from soft_prompt_loss import TitleRowLoss
        finally:
            sys.path.remove(str(PASSAGE / "round4" / "tools"))
        import train.trainer as trainer_module

        class Rows:  # one prompt-only row: inputs 5 6 7, scored at its last two positions
            pairs = [(torch.tensor([5, 6, 7]), torch.tensor([-100, 8, 9]))]

        weight, pad, ignore = 0.25, 2, -100
        inputs = torch.tensor([[5, 6, 7, pad], [4, 6, 7, 3]])
        targets = torch.tensor([[-100, 8, 9, -100], [6, 7, 3, 9]])
        torch.manual_seed(0)
        logits, teacher = torch.randn(2, 4, 12), F.softmax(torch.randn(2, 4, 12), dim=-1)
        loss = TitleRowLoss(Rows(), weight=weight, pad_id=pad, ignore_index=ignore, rows_per_batch=[1])
        saved = trainer_module.teacher_probabilities, trainer_module.soft_target_loss
        try:
            loss.install(trainer_module)
            loss.pending = inputs  # what the replaced teacher_probabilities records for the batch
            soft = trainer_module.soft_target_loss(logits, teacher, targets, 1.0, ignore)
        finally:
            trainer_module.teacher_probabilities, trainer_module.soft_target_loss = saved
        keep = targets != ignore
        n = int(keep.sum())
        total = (1 - weight) * F.cross_entropy(logits[keep], targets[keep], reduction="sum") / n + weight * soft / n
        log_p = F.log_softmax(logits, dim=-1)
        expected = 0.0
        for row in range(2):
            for t in range(4):
                if targets[row, t] == ignore:
                    continue
                s = -(teacher[row, t] * log_p[row, t]).sum()
                h = -log_p[row, t, targets[row, t]]
                expected += s if row == 0 else (1 - weight) * h + weight * s
        torch.testing.assert_close(total, expected / n)
        self.assertEqual((loss.rows, loss.positions, loss.batches), (1, 2, 1))


if __name__ == "__main__":
    unittest.main()

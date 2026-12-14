"""The loss of round 4 at the scored positions of prompt-only items: the starting model's whole distribution.

train.trainer computes, for a batch with N scored positions and anchor weight w,

    loss = (1 - w) * hard / N + w * soft / N

where hard is the summed next-token loss and soft the summed cross entropy between the teacher's distribution
and the student's (train.distillation.soft_target_loss). Round 3 gave prompt-only items the token their base
model chose as the hard target, which made the runs surer than the base model. Here the positions of those
items are scored by the cross entropy with the teacher's distribution alone:

    position of a prompt-only item      s                         (s: soft cross entropy at the position)
    every other scored position         (1 - w) * h + w * s       (h: next-token loss; unchanged)

The trainer is not edited. TitleRowLoss.install replaces the two names the trainer calls,
train.trainer.teacher_probabilities (to see the batch's input ids) and train.trainer.soft_target_loss, in the
running process. The replacement returns

    soft' = sum(s) + (1 - w) / w * sum over prompt-only positions of (s - h)

so that the trainer's own formula gives exactly the table above. Rows are recognised by content: the input ids
of every prompt-only row are kept in a table, and a batch row is one of them when its ids up to the padding are
in the table and its targets are that row's targets. When the caller gives the number of prompt-only rows of
every batch (from the item order), a batch with another number stops the run at once.
"""
import torch
from torch.nn import functional as F


class TitleRowLoss:
    def __init__(self, prompt_only, *, weight, pad_id, ignore_index, rows_per_batch=None):
        if not 0 < weight < 1:
            raise ValueError("The anchor weight must be in (0, 1)")
        self.weight, self.pad_id, self.ignore_index = float(weight), pad_id, ignore_index
        self.rows_per_batch = rows_per_batch
        self.table = {}
        for inputs, targets in prompt_only.pairs:
            key = inputs.numpy().tobytes()
            if key in self.table:
                raise ValueError("Two prompt-only rows have the same input")
            self.table[key] = targets.numpy().tobytes()
        self.longest = max(inputs.numel() for inputs, _ in prompt_only.pairs)
        self.pending = None
        self.rows = self.positions = self.batches = 0
        self.original_probabilities = None

    def flags(self, input_ids, targets):
        """Boolean [B]: which rows of the batch are prompt-only rows."""
        inputs, wanted = input_ids.detach().cpu(), targets.detach().cpu()
        lengths = (inputs != self.pad_id).sum(dim=1).tolist()
        rows = torch.zeros(inputs.shape[0], dtype=torch.bool)
        for row, length in enumerate(lengths):
            if length > self.longest:
                continue
            recorded = self.table.get(inputs[row, :length].contiguous().numpy().tobytes())
            if recorded is None:
                continue
            if wanted[row, :length].contiguous().numpy().tobytes() != recorded or \
                    bool((wanted[row, length:] != self.ignore_index).any()):
                raise ValueError("A batch row has the input of a prompt-only row and other targets")
            rows[row] = True
        return rows

    def probabilities(self, teachers, input_ids, temperature=1.0):
        self.pending = input_ids
        return self.original_probabilities(teachers, input_ids, temperature)

    def soft(self, logits, probabilities, targets, temperature=1.0, ignore_index=-100):
        if temperature != 1.0 or ignore_index != self.ignore_index:
            raise ValueError("The round-4 loss is written for temperature 1 and the datasets' ignore index")
        if logits.shape != probabilities.shape or logits.shape[:2] != targets.shape:
            raise ValueError("Expected logits and probabilities [B,T,V] and targets [B,T]")
        input_ids, self.pending = self.pending, None
        if input_ids is None or input_ids.shape != targets.shape:
            raise ValueError("The batch's input ids were not seen before its loss")
        keep = targets != ignore_index
        student = F.log_softmax(logits.float()[keep], dim=-1)
        per_position = -(probabilities[keep] * student).sum(dim=-1)
        loss = per_position.sum()
        rows = self.flags(input_ids, targets)
        if self.rows_per_batch is not None and (self.batches >= len(self.rows_per_batch)
                                                or int(rows.sum()) != self.rows_per_batch[self.batches]):
            raise ValueError(f"Batch {self.batches}: {int(rows.sum())} rows have the input of a prompt-only row; "
                             "the item order gives another number")
        if bool(rows.any()):
            mask = rows.to(targets.device)[:, None].expand_as(targets)[keep].to(per_position.dtype)
            hard = F.nll_loss(student, targets[keep], reduction="none")
            loss = loss + (1 - self.weight) / self.weight * ((per_position - hard) * mask).sum()
            self.rows += int(rows.sum())
            self.positions += int(mask.sum().item())
        self.batches += 1
        if not torch.isfinite(loss):
            raise ValueError("Non-finite distillation loss")
        return loss

    def install(self, trainer_module):
        if self.original_probabilities is not None:
            raise ValueError("Already installed")
        self.original_probabilities = trainer_module.teacher_probabilities
        trainer_module.teacher_probabilities = self.probabilities
        trainer_module.soft_target_loss = self.soft
        return self

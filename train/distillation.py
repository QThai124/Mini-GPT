"""Soft targets from frozen teacher models for the training loss (opt-in).

The teachers are finished models with the student's tokenizer. Their mixture
is the mean of their predicted probabilities at every position; the student
minimises a weighted sum of the usual next-token loss and the cross entropy
between that mixture and its own prediction. The exported student is an
ordinary model: nothing changes at inference.
"""

import math

import torch
from torch.nn import functional as F

from .checkpoint import load_checkpoint
from .common import create_model, file_hash


def validate(settings):
    """Return (weight, temperature) of a ``distillation`` config block."""
    weight, temperature = settings.get("weight"), settings.get("temperature", 1.0)
    for name, value in (("weight", weight), ("temperature", temperature)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"distillation {name} must be a finite number")
    if not 0 < weight <= 1 or temperature <= 0:
        raise ValueError("distillation needs 0 < weight <= 1 and temperature > 0")
    return float(weight), float(temperature)


def load_teachers(paths, hashes, tokenizer_sha256, model_config):
    """Frozen teachers in evaluation mode; each file must match its recorded hash and the tokenizer."""
    if not paths or len(paths) != len(hashes):
        raise ValueError("distillation needs teacher checkpoints and one SHA-256 for each")
    teachers = []
    for path, expected in zip(paths, hashes):
        if file_hash(path) != expected:
            raise ValueError(f"Teacher checkpoint differs from its recorded hash: {path}")
        saved = load_checkpoint(path)
        if saved["provenance"].get("tokenizer_sha256") != tokenizer_sha256:
            raise ValueError(f"Teacher tokenizer differs from the manifest: {path}")
        config = dict(saved["model_config"])
        if (config["vocab_size"], config["context_length"]) != (
            model_config["vocab_size"],
            model_config["context_length"],
        ):
            raise ValueError(f"Teacher vocabulary or context differs from the student: {path}")
        if config.get("model_type", "gpt") == "gpt":
            config["attention_backend"] = model_config.get("attention_backend", "manual")
        teacher = create_model(config)
        teacher.load_state_dict(saved["model"], strict=True)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teachers.append(teacher)
    return teachers


@torch.no_grad()
def teacher_probabilities(teachers, input_ids, temperature=1.0):
    """Mean over the teachers of softmax(logits / temperature), FP32, shape [B, T, V]."""
    total = None
    for teacher in teachers:
        if teacher.training:
            raise ValueError("Teachers must be in evaluation mode")
        probabilities = F.softmax(teacher(input_ids).float() / temperature, dim=-1)
        total = probabilities if total is None else total.add_(probabilities)
    return total.div_(len(teachers))


def soft_target_loss(logits, probabilities, targets, temperature=1.0, ignore_index=-100):
    """Cross entropy between the teacher mixture and the student, summed over scored positions.

    Multiplied by temperature squared, so its gradient keeps the scale of the
    next-token loss when the temperature changes.
    """
    if logits.shape != probabilities.shape or logits.shape[:2] != targets.shape:
        raise ValueError("Expected logits and probabilities [B,T,V] and targets [B,T]")
    keep = targets != ignore_index
    student = F.log_softmax(logits.float()[keep] / temperature, dim=-1)
    loss = -(probabilities[keep] * student).sum() * temperature**2
    if not torch.isfinite(loss):
        raise ValueError("Non-finite distillation loss")
    return loss

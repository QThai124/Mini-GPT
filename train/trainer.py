"""Shared trainer with token-weighted accumulation and exact update-boundary resume."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import islice
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

from data.next_token_loader import _collate_windows
from functools import partial
from evaluate.metrics import evaluate, metrics_from_totals, token_loss, sequence_loss
from .checkpoint import load_checkpoint, restore_rng, rng_state, save_checkpoint
from .common import resolve_device, write_json
from .distillation import soft_target_loss, teacher_probabilities
from .runtime import configure_runtime, prepare_cuda_environment, runtime_provenance


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 16
    grad_accumulation: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1
    clip_norm: float = 1.0
    seed: int = 42
    device: str = "auto"
    precision: str = "fp32"
    eval_every: int = 200
    checkpoint_every: int = 200
    max_steps: int | None = None
    deterministic: bool = True
    allow_tf32: bool = False
    cudnn_enabled: bool = False
    dynamic_padding: bool = False
    loss_reduction: str = 'token_mean'
    unlikelihood_weight: float = 0.0
    unlikelihood_every: int = 2
    unlikelihood_batch_size: int = 8
    unlikelihood_prefix_length: int = 64
    unlikelihood_continuation_length: int = 96
    unlikelihood_ngram_size: int = 8

    def __post_init__(self):
        if self.loss_reduction not in ('token_mean', 'sequence_mean'):
            raise ValueError('Unknown loss reduction')
        if not math.isfinite(self.unlikelihood_weight) or self.unlikelihood_weight < 0:
            raise ValueError('unlikelihood_weight must be finite and nonnegative')
        for name in (
            'unlikelihood_every',
            'unlikelihood_batch_size',
            'unlikelihood_prefix_length',
            'unlikelihood_continuation_length',
            'unlikelihood_ngram_size',
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.unlikelihood_weight and self.loss_reduction != 'token_mean':
            raise ValueError('Experimental unlikelihood requires native language token_mean loss')
        for name in ("deterministic", "allow_tf32", "cudnn_enabled", "dynamic_padding"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("epochs", "batch_size", "grad_accumulation", "eval_every", "checkpoint_every"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_steps is not None and (not isinstance(self.max_steps, int) or self.max_steps < 1):
            raise ValueError("max_steps must be a positive integer or null")
        if self.warmup_steps < 0 or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Invalid learning-rate schedule")
        for name in ("learning_rate", "clip_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        for name in ("adam_beta1", "adam_beta2"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value < 1
            ):
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16")


def learning_rate(step, total_steps, config):
    warmup = min(config.warmup_steps, total_steps)
    if step < warmup:
        return config.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup - 1)
    return config.learning_rate * (
        config.min_lr_ratio + (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    )


def epoch_loader(dataset, config, epoch, offset):
    # A per-epoch permutation and sample offset avoid replaying skipped batches.
    # Its generator is independent of dropout's global RNG.
    generator = torch.Generator().manual_seed(config.seed + epoch)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    collate = partial(
        _collate_windows,
        context_length=dataset.context_length,
        pad_id=dataset.special_token_ids["<pad>"],
        ignore_index=dataset.ignore_index,
        dynamic_padding=config.dynamic_padding,
    )
    return DataLoader(
        Subset(dataset, order[offset:]),
        batch_size=config.batch_size,
        collate_fn=collate,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )


def train_model(
    model,
    train_dataset,
    val_loader,
    config,
    run_dir,
    provenance,
    model_config,
    *,
    resume=None,
    stop_after_steps=None,
    teachers=None,
    distillation_weight=0.0,
    distillation_temperature=1.0,
):
    """Train to the scheduled end or a pause.

    ``teachers`` (frozen models in evaluation mode) add soft targets: the loss becomes
    (1 - weight) * next-token loss + weight * cross entropy with the mean of the teachers'
    predictions (``train.distillation``). The caller records them in ``provenance``.
    """
    if bool(teachers) != (distillation_weight > 0):
        raise ValueError("Teachers and a positive distillation weight go together")
    if teachers and config.loss_reduction != 'token_mean':
        raise ValueError("Distillation supports the token-mean loss only")
    device = resolve_device(config.device)
    if device.type == "cuda":
        # Capability queries may initialize CUDA too; establish policy first.
        prepare_cuda_environment()
    if config.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 training requires a supported CUDA device")
    if len(train_dataset) == 0:
        raise ValueError("Empty training dataset")
    if config.unlikelihood_weight:
        if model_config.get('model_type') != 'gpt':
            raise ValueError('Experimental unlikelihood supports GPT only')
        if config.unlikelihood_prefix_length + config.unlikelihood_continuation_length > model_config['context_length']:
            raise ValueError('Unlikelihood sequence exceeds model context')
        if hasattr(train_dataset, 'records'):
            raise ValueError('Unlikelihood must use native language data, not instruction prompts')
    configure_runtime(config, model, device)
    model.to(device)
    for teacher in teachers or ():
        teacher.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.adam_beta1, config.adam_beta2),
    )
    per_epoch = math.ceil(math.ceil(len(train_dataset) / config.batch_size) / config.grad_accumulation)
    total_steps = per_epoch * config.epochs
    if config.max_steps is not None:
        total_steps = min(total_steps, config.max_steps)
    state = {"epoch": 0, "sample_offset": 0, "step": 0, "tokens_seen": 0, "best_val_loss": None, "elapsed_seconds": 0.0}
    runtime = runtime_provenance(device, config.precision)
    run_dir = Path(run_dir)
    if resume is None:
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        saved = load_checkpoint(resume)
        if saved.get("format_version") != 2:
            raise ValueError(
                "Legacy checkpoint: use its frozen source/environment for exact resume; evaluation remains supported"
            )
        if saved["train_config"] != asdict(config) or saved["model_config"] != model_config:
            raise ValueError("Resume config does not match the checkpoint")
        if saved["provenance"] != provenance or saved["schedule"]["total_steps"] != total_steps:
            raise ValueError("Resume data/source provenance or schedule differs")
        if saved["runtime"] != runtime:
            changed = sorted(
                key for key in set(saved["runtime"]) | set(runtime) if saved["runtime"].get(key) != runtime.get(key)
            )
            raise ValueError(f"Exact resume runtime differs: {', '.join(changed)}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "metrics.jsonl"
        if log_path.exists():
            try:
                previous = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Incomplete metrics log; preserve it and resume into a fresh output directory"
                ) from error
            if previous and previous[-1]["step"] > state["step"]:
                raise ValueError("Logs are newer than this checkpoint; resume into a fresh output directory")
            if previous and previous[-1]["step"] != state["step"]:
                raise ValueError("Logs end before this checkpoint; resume into a fresh output directory")
            if any(right["step"] != left["step"] + 1 for left, right in zip(previous, previous[1:])):
                raise ValueError("Metrics log has missing or duplicate steps; resume into a fresh output directory")
        restore_rng(saved["rng"])
    if stop_after_steps is not None and stop_after_steps <= state["step"]:
        raise ValueError("stop_after_steps must exceed the saved update count")

    write_json(
        run_dir / "config.json",
        {"train": asdict(config), "model": model_config, "provenance": provenance, "total_steps": total_steps},
    )
    write_json(run_dir / "environment.json", runtime)
    baseline_elapsed = state["elapsed_seconds"]
    start = perf_counter()
    session_tokens = 0
    validation = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def checkpoint(path):
        state["elapsed_seconds"] = baseline_elapsed + perf_counter() - start
        save_checkpoint(
            path,
            {
                "format_version": 2,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_config": asdict(config),
                "model_config": model_config,
                "provenance": provenance,
                "runtime": runtime,
                "schedule": {"name": "linear_warmup_cosine", "total_steps": total_steps},
                "state": dict(state),
                "rng": rng_state(),
            },
        )

    model.train()
    while state["step"] < total_steps:
        iterator = iter(epoch_loader(train_dataset, config, state["epoch"], state["sample_offset"]))
        while group := list(islice(iterator, config.grad_accumulation)):
            total_targets = sum(int((batch["targets"] != -100).sum()) for batch in group)
            total_examples = sum(batch['input_ids'].shape[0] for batch in group)
            if total_targets == 0:
                raise ValueError("No valid targets in accumulated update")
            lr = learning_rate(state["step"], total_steps, config)
            for parameters in optimizer.param_groups:
                parameters["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            nlls, softs = [], []
            for batch in group:
                x, y = (batch[key].to(device) for key in ("input_ids", "targets"))
                context = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if config.precision == "bf16"
                    else nullcontext()
                )
                with context:
                    if config.loss_reduction == 'sequence_mean':
                        nll, count, example_sum = sequence_loss(model(x), y)
                        loss = example_sum / total_examples
                    else:
                        logits = model(x)
                        nll, count = token_loss(logits, y)
                        loss = nll / total_targets
                        if teachers:
                            soft = soft_target_loss(
                                logits,
                                teacher_probabilities(teachers, x, distillation_temperature),
                                y,
                                distillation_temperature,
                            )
                            loss = (1 - distillation_weight) * loss + distillation_weight * soft / total_targets
                            softs.append(soft.item())
                loss.backward()
                nlls.append(nll.item())
            auxiliary = None
            if config.unlikelihood_weight and (state['step'] + 1) % config.unlikelihood_every == 0:
                from train.unlikelihood import sequence_penalty

                context = (
                    torch.autocast(device_type='cuda', dtype=torch.bfloat16)
                    if config.precision == 'bf16'
                    else nullcontext()
                )
                with context:
                    penalty, counts = sequence_penalty(
                        model,
                        group[0]['input_ids'].to(device),
                        prefix_length=config.unlikelihood_prefix_length,
                        continuation_length=config.unlikelihood_continuation_length,
                        batch_size=config.unlikelihood_batch_size,
                        ngram_size=config.unlikelihood_ngram_size,
                        special_ids=train_dataset.special_token_ids,
                    )
                auxiliary = dict(
                    **counts,
                    mean_penalty=0.0 if penalty is None else float(penalty.detach()),
                    weight=config.unlikelihood_weight,
                )
                if penalty is not None:
                    (penalty * config.unlikelihood_weight).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
            optimizer.step()
            state["step"] += 1
            state["tokens_seen"] += total_targets
            session_tokens += total_targets
            state["sample_offset"] += sum(batch["input_ids"].shape[0] for batch in group)
            end_epoch = state["sample_offset"] == len(train_dataset)
            if end_epoch:
                state["epoch"] += 1
                state["sample_offset"] = 0
            interrupted = stop_after_steps is not None and state["step"] >= stop_after_steps
            final = state["step"] >= total_steps
            event = {
                "step": state["step"],
                "epoch": state["epoch"],
                "tokens_seen": state["tokens_seen"],
                "learning_rate": lr,
                "gradient_norm": float(norm),
                "train": metrics_from_totals(math.fsum(nlls), total_targets),
            }
            if auxiliary is not None:
                event['unlikelihood'] = auxiliary
            if teachers:
                event["distillation"] = {"mean_soft_loss": math.fsum(softs) / total_targets}
            improved = False
            if state["step"] % config.eval_every == 0 or end_epoch or final:
                validation = evaluate(
                    model, val_loader, device=device, expected_targets=val_loader.dataset.target_count
                )
                event["validation"] = validation
                improved = state["best_val_loss"] is None or validation["mean_nll"] < state["best_val_loss"]
                if improved:
                    state["best_val_loss"] = validation["mean_nll"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                event["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device)
            event["elapsed_seconds"] = baseline_elapsed + perf_counter() - start
            event["session_tokens_per_second"] = session_tokens / max(perf_counter() - start, 1e-9)
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            if improved:
                checkpoint(run_dir / "best.pt")
            if state["step"] % config.checkpoint_every == 0 or end_epoch or final or interrupted:
                checkpoint(run_dir / "last.pt")
            if final or interrupted:
                result = {
                    "status": "completed" if final else "paused",
                    "state": dict(state),
                    "last_validation": validation,
                    "provenance": provenance,
                }
                write_json(run_dir / "summary.json", result)
                return result
            if end_epoch:
                break
    return {"status": "already_completed", "state": state}

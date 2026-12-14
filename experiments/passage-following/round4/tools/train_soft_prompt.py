"""A round-3 run (round3/tools/train_prompt_only.py) whose prompt-only items are scored against the starting
model's whole distribution instead of the token it chose.

    python train_soft_prompt.py TOKEN_CACHE --config FILE --run-dir DIR [--stop-after-steps N] [--threads N]

Run from the source root with the source root, passage/tools, passage/round3/tools and passage/round4/tools on
PYTHONPATH. The config is that of train_prompt_only.py with one more key in its prompt_only block:
  prompt_only.target      "teacher"

Items, their order and the anchor are those of the round-3 run with the same seed and share. The one change is
the loss at the scored positions of the prompt-only items (soft_prompt_loss.py): the cross entropy with the
starting model's distribution, weight 1, no hard target. train.trainer.train_model runs unchanged; two names
it calls are replaced in this process. The loss is given the number of prompt-only rows of every batch, as
the item order gives it, and stops the run at a batch where it finds another number; the total is written to
RUN_DIR/title-rows.json. The trainer's "mean_soft_loss" in metrics.jsonl is the replaced function's value per
scored token (it holds the correction term of the prompt-only positions) and is not a cross entropy.
"""
import argparse
import json
from pathlib import Path

import torch

import train.trainer as trainer_module
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from train.checkpoint import load_checkpoint
from train.common import create_model, data_provenance, file_hash, read_json, seed_everything, source_provenance
from train.distillation import load_teachers
from train.trainer import TrainConfig, train_model

from passage_data import PassageDataset
from prompt_only_data import PromptOnlyDataset, ThreeWayDataset
from soft_prompt_loss import TitleRowLoss


def read_settings(config):
    """The checks of train_prompt_only.py on a config, plus the target of the prompt-only items."""
    settings = TrainConfig(**config["train"])
    if (settings.epochs != 1 or settings.max_steps is not None or settings.grad_accumulation != 1
            or settings.loss_reduction != "token_mean"):
        raise ValueError("The mixed run takes one epoch, no step limit, no accumulation and the token-mean loss")
    steps, share = config["steps"], config["grounded_share"]
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    weight = config["anchor"]["weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < weight < 1:
        raise ValueError("anchor.weight must be a number in (0, 1)")
    prompt_share = config["prompt_only"]["share"]
    if isinstance(prompt_share, bool) or not isinstance(prompt_share, (int, float)) or not 0 < prompt_share < 1:
        raise ValueError("prompt_only.share must be a number in (0, 1)")
    if config["prompt_only"].get("target") != "teacher":
        raise ValueError("This entry point is for prompt_only.target 'teacher'")
    return settings, steps, share, float(weight), prompt_share


def datasets(config, settings, steps, share, prompt_share, manifest, root, cache):
    """Plain train and val windows, passage-following examples, prompt-only rows and their mix."""
    manifest_path = config["manifest"]
    plain = NextTokenDataset("train", root, manifest_path=manifest_path, token_cache_directory=cache)
    val = NextTokenDataset("val", root, manifest_path=manifest_path, token_cache_directory=cache)
    passage = PassageDataset(config["passage_manifest"], "train", root=root,
                             tokenizer_sha256=manifest["tokenizer"]["sha256"])
    prompt_only = PromptOnlyDataset(config["prompt_only"]["manifest"], config["prompt_only"]["base"], root=root,
                                    tokenizer_sha256=manifest["tokenizer"]["sha256"],
                                    checkpoint_sha256=config["init_checkpoint_sha256"])
    train = ThreeWayDataset(plain, passage, prompt_only, size=steps * settings.batch_size, share=share,
                            prompt_share=prompt_share, seed=settings.seed)
    return plain, val, passage, prompt_only, train


def first_epoch_order(train, settings):
    """Item positions in the order train.trainer.epoch_loader reads them in its first epoch."""
    generator = torch.Generator().manual_seed(settings.seed)
    return torch.randperm(len(train), generator=generator).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = Path.cwd()
    config = read_json(args.config)
    settings, steps, share, weight, prompt_share = read_settings(config)
    model_config = read_json(root / config["model_config"])
    manifest_path = config["manifest"]
    manifest = read_json(root / manifest_path)
    # The teacher is built before the seed is set, so the random numbers of the run itself (the student's
    # dropout) are drawn as in train_prompt_only.py with the same seed.
    teachers = load_teachers([config["init_checkpoint"]], [config["init_checkpoint_sha256"]],
                             manifest["tokenizer"]["sha256"], model_config)
    seed_everything(settings.seed)
    if (model_config["vocab_size"] != manifest["tokenizer"]["vocab_size"]
            or model_config["pad_token_id"] != manifest["tokenizer"]["special_token_ids"]["<pad>"]
            or model_config.get("context_length", 128) != manifest["batch_contract"]["context_length"]):
        raise ValueError("Model/tokenizer/context contract mismatch")
    if file_hash(config["init_checkpoint"]) != config["init_checkpoint_sha256"]:
        raise ValueError("The starting checkpoint differs from its recorded checksum")
    saved = load_checkpoint(config["init_checkpoint"])
    if saved["model_config"] != model_config:
        raise ValueError("The starting checkpoint has another model description")
    if saved["provenance"]["tokenizer_sha256"] != manifest["tokenizer"]["sha256"]:
        raise ValueError("The starting checkpoint was trained with another tokenizer")
    plain, val, passage, prompt_only, train = datasets(config, settings, steps, share, prompt_share, manifest,
                                                       root, args.cache)
    tools = Path(__file__).resolve().parent
    round3 = tools.parents[1] / "round3" / "tools"
    provenance = {**data_provenance(root, manifest_path), **source_provenance(root),
                  "purpose": config.get("purpose", "experiment"),
                  "init_checkpoint_sha256": config["init_checkpoint_sha256"],
                  "init_step": saved["state"]["step"],
                  "anchor": {"teacher_sha256": config["init_checkpoint_sha256"], "weight": weight,
                             "temperature": 1.0,
                             "scope": "every scored token; at prompt-only items it is the whole loss"},
                  "mix": {"steps": steps, "grounded_share": share, "examples": train.examples,
                          "plain_windows": train.windows, "prompt_only_share": float(prompt_share),
                          "prompt_only_items": train.prompts, "prompt_only_rows": len(prompt_only),
                          "prompt_only_base": config["prompt_only"]["base"],
                          "prompt_only_target": "teacher",
                          "prompt_only_manifest_sha256": prompt_only.manifest_sha256,
                          "prompt_only_rows_sha256": prompt_only.sha256,
                          "passage_manifest_sha256": file_hash(config["passage_manifest"]),
                          "passage_train_sha256": passage.sha256,
                          "entry_sha256": file_hash(__file__),
                          "loss_module_sha256": file_hash(tools / "soft_prompt_loss.py"),
                          "data_module_sha256": file_hash(tools.parents[1] / "tools" / "passage_data.py"),
                          "prompt_only_module_sha256": file_hash(round3 / "prompt_only_data.py")}}
    model = create_model(model_config)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    order, size = first_epoch_order(train, settings), settings.batch_size
    per_batch = [sum(train.items[index][0] == 2 for index in order[start:start + size])
                 for start in range(0, len(order), size)]
    patch = TitleRowLoss(prompt_only, weight=weight, pad_id=train.special_token_ids["<pad>"],
                         ignore_index=train.ignore_index, rows_per_batch=per_batch).install(trainer_module)
    result = train_model(model, train, build_dataloader(val, batch_size=settings.batch_size), settings,
                         args.run_dir, provenance, model_config, stop_after_steps=args.stop_after_steps,
                         teachers=teachers, distillation_weight=weight, distillation_temperature=1.0)
    done = result["state"]["step"]
    expected = sum(per_batch[:done])
    record = {"updates": done, "batches_scored": patch.batches, "rows": patch.rows, "expected_rows": expected,
              "positions": patch.positions, "anchor_weight": weight, "target": "teacher"}
    (args.run_dir / "title-rows.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(result["status"], "updates:", done, "best validation NLL:", result["state"]["best_val_loss"],
          "examples:", train.examples, "plain windows:", train.windows, "prompt-only items:", train.prompts,
          "anchor weight:", weight, "prompt-only rows scored against the teacher:", patch.rows,
          "positions:", patch.positions)
    if patch.rows != expected or patch.batches != done:
        raise SystemExit(f"The loss treated {patch.rows} rows as prompt-only items in {patch.batches} batches; "
                         f"the item order gives {expected} rows in {done} batches")


if __name__ == "__main__":
    main()

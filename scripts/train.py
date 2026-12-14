"""Train or resume an LSTM/GPT run; all model/data choices come from JSON.

The optional config key ``initialization`` is ``default`` (PyTorch layer
defaults, the historical behaviour) or ``normal`` (``initialize_gpt_normal``).
"""

import argparse
from pathlib import Path

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from train.common import create_model, data_provenance, read_json, seed_everything, source_provenance
from train.initialization import initialize_gpt_normal
from train.trainer import TrainConfig, train_model

INITIALIZATIONS = ("default", "normal")


def build_model(model_config, initialization="default", *, resume=None):
    """A new model; ``normal`` applies ``initialize_gpt_normal`` to a fresh GPT, never on resume."""
    if initialization not in INITIALIZATIONS:
        raise ValueError(f"initialization must be one of {', '.join(INITIALIZATIONS)}")
    if initialization == "normal" and model_config.get("model_type") != "gpt":
        raise ValueError("normal initialization supports GPT only")
    model = create_model(model_config)
    if initialization == "normal" and resume is None:
        initialize_gpt_normal(model)
    return model


def check_contract(model_config, manifest):
    """Raise unless the model matches the manifest's tokenizer and window length.

    A GPT config names its context length (128 when absent, as in the first
    configs). An LSTM has no position limit, so it reads the manifest's windows.
    """
    tokenizer, context = manifest["tokenizer"], manifest["batch_contract"]["context_length"]
    model_context = (
        model_config.get("context_length", 128) if model_config.get("model_type", "gpt") == "gpt" else context
    )
    if (
        model_config["vocab_size"] != tokenizer["vocab_size"]
        or model_config["pad_token_id"] != tokenizer["special_token_ids"]["<pad>"]
        or model_context != context
    ):
        raise ValueError("Model/tokenizer/context contract mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = Path.cwd()
    config = read_json(args.config)
    settings = TrainConfig(**config["train"])
    seed_everything(settings.seed)
    model_config = read_json(root / config["model_config"])
    manifest_path = config["manifest"]
    manifest = read_json(root / manifest_path)
    check_contract(model_config, manifest)
    train = NextTokenDataset("train", root, manifest_path=manifest_path)
    val = NextTokenDataset("val", root, manifest_path=manifest_path)
    validation = build_dataloader(val, batch_size=settings.batch_size)
    initialization = config.get("initialization", "default")
    provenance = {
        **data_provenance(root, manifest_path),
        **source_provenance(root),
        "purpose": config.get("purpose", "experiment"),
    }
    if initialization != "default":
        provenance["initialization"] = initialization
    model = build_model(model_config, initialization, resume=args.resume)
    result = train_model(
        model,
        train,
        validation,
        settings,
        args.run_dir,
        provenance,
        model_config,
        resume=args.resume,
        stop_after_steps=args.stop_after_steps,
    )
    print(
        result["status"], "updates:", result["state"]["step"], "best validation NLL:", result["state"]["best_val_loss"]
    )


if __name__ == "__main__":
    main()

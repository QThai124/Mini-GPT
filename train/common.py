"""Small shared helpers; keep run provenance separate from model code."""

import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from models import GPTConfig, GPTLanguageModel, LSTMConfig, LSTMLanguageModel


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(config):
    values = dict(config)
    kind = values.pop("model_type")
    if kind == "gpt":
        return GPTLanguageModel(GPTConfig(**values))
    if kind == "lstm":
        return LSTMLanguageModel(LSTMConfig(**values))
    raise ValueError(f"Unknown model type: {kind}")


def resolve_device(requested):
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                          else "cpu" if requested == "auto" else requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def source_provenance(root, schema=1):
    """Keep schema1 hashes reproducible; schema2 also locks inference and config.

    Run outputs and documentation are excluded so writing logs/status does not
    change the executable input lock. Dataset/tokenizer hashes are separate.
    """
    if schema not in (1, 2):
        raise ValueError('Unknown source hash schema')
    root = Path(root)
    digest = hashlib.sha256()
    paths = []
    for folder in ("data", "models", "train", "evaluate", "scripts"):
        paths.extend(sorted((root / folder).glob("**/*.py")))
    if schema == 2:
        digest.update(b'Mini-GPT source schema 2\0')
        paths.extend(sorted((root/'inference').glob('**/*.py')))
        paths.extend(sorted((root/'configs').glob('**/*.json')))
        paths.extend(sorted(root.glob('requirements*.txt')))
        if (root/'pyproject.toml').exists():
            paths.append(root/'pyproject.toml')
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, True
    result = {"commit": commit, "dirty": dirty, "source_sha256": digest.hexdigest()}
    if schema == 2:
        result['source_hash_schema'] = 2
    return result


def data_provenance(root, manifest_path):
    root = Path(root)
    manifest = read_json(root / manifest_path)
    tokenizer_sha = file_hash(root / manifest["tokenizer"]["file"])
    if tokenizer_sha != manifest["tokenizer"]["sha256"]:
        raise ValueError("Tokenizer checksum differs from the dataset manifest")
    return {"data_version": manifest["version"], "manifest_path": str(manifest_path),
            "manifest_sha256": file_hash(root / manifest_path), "tokenizer_sha256": tokenizer_sha,
            "split_sha256": {name: record["sha256"] for name, record in manifest["split"]["files"].items()},
            "context_length": manifest["batch_contract"]["context_length"]}

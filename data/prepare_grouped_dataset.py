"""Train a new tokenizer on grouped train only and freeze a versioned dataset.

Run after split_grouped_vi_wikipedia. The manifest is published last, after
every split has passed checksum, grouping and tokenizer round-trip checks.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers
from tokenizers import Tokenizer, pre_tokenizers

from .split_grouped_vi_wikipedia import audit_splits
from .split_vi_wikipedia import digest
from .vi_tokenizer import SPECIAL_TOKENS, VOCAB_SIZE, encode_document, train_tokenizer


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def prepare_dataset(project_root=Path("."), dataset_dir=Path("outputs/v2-grouped")):
    root = Path(project_root).resolve()
    folder = (root / dataset_dir).resolve()
    relative = folder.relative_to(root)
    manifest_path = folder / "manifest.json"
    tokenizer_dir = folder / "tokenizer"
    if manifest_path.exists() or tokenizer_dir.exists():
        raise FileExistsError("Dataset/tokenizer output already exists; verify it instead of overwriting")
    split_path = folder / "splits/manifest-chia-tap.json"
    split_bytes = split_path.read_bytes()
    metadata = json.loads(split_bytes)
    if metadata["version"] != "v2-grouped":
        raise ValueError("Expected a v2-grouped split manifest")
    reference = json.loads((root / "outputs/ngay-2/manifest-v1.json").read_text(encoding="utf-8"))
    if metadata["input_sha256"] != reference["cleaning"]["cleaned_sha256"]:
        raise ValueError("Grouped splits refer to a different cleaned corpus")

    splits = {}
    for name in ("train", "val", "test"):
        record = metadata["splits"][name]
        path = folder / "splits" / record["file"]
        path.resolve().relative_to(folder / "splits")
        raw = path.read_bytes()
        if digest(raw) != record["sha256"]:
            raise ValueError(f"Wrong split checksum: {name}")
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != record["article_count"] or [row["id"] for row in rows] != record["article_ids"]:
            raise ValueError(f"Wrong article count/order: {name}")
        if not rows:
            raise ValueError(f"Empty split: {name}")
        splits[name] = rows
    overlaps, template_review = audit_splits(splits)

    # Validation and test text are never passed to the BPE trainer.
    tokenizer = train_tokenizer(row["text"] for row in splits["train"])
    tokenizer_bytes = (tokenizer.to_str(pretty=True) + "\n").encode("utf-8")
    reloaded = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    reloaded.encode_special_tokens = True
    special_ids = {token: reloaded.token_to_id(token) for token in SPECIAL_TOKENS}
    if reloaded.get_vocab_size() != VOCAB_SIZE or special_ids != {"<bos>": 0, "<eos>": 1, "<pad>": 2}:
        raise ValueError("The new tokenizer must match the shared 8192-token model interface")
    if any(reloaded.token_to_id(char) is None for char in pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("Missing byte alphabet entries")

    statistics = {}
    records = {}
    for name, rows in splits.items():
        targets = sum(len(encode_document(reloaded, row["text"], special_ids)) - 1 for row in rows)
        record = metadata["splits"][name]
        byte_count = sum(len(row["text"].encode("utf-8")) for row in rows)
        if byte_count != record["text_bytes"]:
            raise ValueError(f"Wrong text byte count: {name}")
        statistics[name] = {
            "articles": len(rows),
            "text_bytes_utf8": byte_count,
            "content_tokens": targets - len(rows),
            "expected_targets_with_eos": targets,
            "round_trip_passed": len(rows),
            "articles_with_reserved_ids_in_text": 0,
            "sha256": record["sha256"],
        }
        records[name] = {
            "file": (relative / "splits" / record["file"]).as_posix(),
            "sha256": record["sha256"],
            "ordered_article_ids_sha256": record["ordered_article_ids_sha256"],
            "articles": len(rows),
            "text_bytes_utf8": byte_count,
            "content_tokens": targets - len(rows),
            "expected_targets_with_eos": targets,
        }
        print(f"{name}: {len(rows)} articles, {targets} targets; round-trip pass", flush=True)

    probes = {}
    for name, text in {
        "unicode_and_newlines": "Ha\u0300 No\u0323\u0302i.\r\nĐà Nẵng có nắng.",
        "literal_special_tokens": "Mẫu <bos> và <eos> với <pad>.",
    }.items():
        ids = encode_document(reloaded, text, special_ids)[1:-1]
        probes[name] = {"text": text, "ids": ids, "decoded": reloaded.decode(ids)}
    audit = {
        "version": "v2-grouped",
        "tokenizer_sha256": digest(tokenizer_bytes),
        "split_manifest_sha256": digest(split_bytes),
        "splits": statistics,
        "probes": probes,
        "exact_overlap_checks": overlaps,
        "repeated_template_review": template_review,
    }
    tokenizer_config = {
        "version": "v2-grouped",
        "algorithm": "byte-level BPE",
        "vocab_size": VOCAB_SIZE,
        "tokenizers_version": tokenizers.__version__,
        "special_token_ids": special_ids,
        "tokenizer_sha256": digest(tokenizer_bytes),
        "training_input": {
            "split": "train",
            "sha256": records["train"]["sha256"],
            "articles": records["train"]["articles"],
            "split_manifest_sha256": digest(split_bytes),
        },
    }
    audit_bytes = json_bytes(audit)
    manifest = {
        "version": "v2-grouped",
        "source": reference["source"],
        "selection": reference["selection"],
        "cleaning": reference["cleaning"],
        "split": {
            "seed": metadata["seed"],
            "rule": metadata["split_rule"],
            "manifest": (relative / "splits/manifest-chia-tap.json").as_posix(),
            "manifest_sha256": digest(split_bytes),
            "files": records,
            "exact_overlap_checks": overlaps,
        },
        "tokenizer": {
            "file": (relative / "tokenizer/tokenizer.json").as_posix(),
            "config": (relative / "tokenizer/config.json").as_posix(),
            "sha256": digest(tokenizer_bytes),
            "algorithm": "byte-level BPE",
            "vocab_size": VOCAB_SIZE,
            "special_token_ids": special_ids,
            "training_split": "train",
            "training_file_sha256": records["train"]["sha256"],
            "tokenizers_version": tokenizers.__version__,
            "encode_special_tokens": True,
        },
        "batch_contract": {"context_length": 128, "target_ignore_index": -100, "padding_side": "right"},
        "audit": {
            "statistics": (relative / "tokenizer/audit.json").as_posix(),
            "statistics_sha256": digest(audit_bytes),
            "round_trip_passed": sum(len(rows) for rows in splits.values()),
            "templates_present_across_splits": 0,
        },
    }
    with TemporaryDirectory(prefix="prepare-", dir=folder) as temporary:
        stage = Path(temporary)
        (stage / "tokenizer").mkdir()
        (stage / "tokenizer/tokenizer.json").write_bytes(tokenizer_bytes)
        (stage / "tokenizer/config.json").write_bytes(json_bytes(tokenizer_config))
        (stage / "tokenizer/audit.json").write_bytes(audit_bytes)
        (stage / "manifest.json").write_bytes(json_bytes(manifest))
        (stage / "tokenizer").rename(tokenizer_dir)
        (stage / "manifest.json").rename(manifest_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--dataset-dir", type=Path, default=Path("outputs/v2-grouped"))
    args = parser.parse_args()
    prepare_dataset(args.project_root, args.dataset_dir)
    print("Grouped dataset and train-only tokenizer verified; manifest ready.")


if __name__ == "__main__":
    main()

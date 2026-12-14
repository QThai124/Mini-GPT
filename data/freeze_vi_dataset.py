"""Verify the day-two split and tokenizer artifacts and write the v1 manifest."""

import hashlib
import json
from pathlib import Path

from vi_tokenizer import load_text_tokenizer

ROOT = Path("outputs/ngay-2")
SPLIT_DIR = ROOT / "splits"
TOKENIZER_DIR = ROOT / "tokenizer-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    source = read_json(ROOT / "wiki-vi-tap-con-nguon.json")
    split_path = SPLIT_DIR / "manifest-chia-tap.json"
    split_bytes = split_path.read_bytes()
    split_metadata = json.loads(split_bytes)
    config = read_json(TOKENIZER_DIR / "thong-so-tokenizer-v1.json")
    audit_path = TOKENIZER_DIR / "thong-ke-corpus-v1.json"
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes)

    tokenizer_path = TOKENIZER_DIR / "tokenizer.json"
    tokenizer_sha256 = digest(tokenizer_path.read_bytes())
    if tokenizer_sha256 != config["tokenizer_sha256"] or tokenizer_sha256 != audit["tokenizer_sha256"]:
        raise ValueError("Tokenizer configuration, audit, and file do not match")
    split_sha256 = digest(split_bytes)
    if (
        split_sha256 != config["training_input"]["split_manifest_sha256"]
        or split_sha256 != audit["split_manifest_sha256"]
    ):
        raise ValueError("The tokenizer configuration and audit refer to a different split manifest")
    if any(any(counts.values()) for counts in split_metadata["exact_overlap_checks"].values()):
        raise ValueError("The split manifest records overlap")
    if config["training_input"]["sha256"] != split_metadata["splits"]["train"]["sha256"]:
        raise ValueError("The tokenizer was trained on a different input")

    split_records = {}
    for name, record in split_metadata["splits"].items():
        path = SPLIT_DIR / record["file"]
        checksum = digest(path.read_bytes())
        stats = audit["splits"][name]
        if checksum != record["sha256"] or checksum != stats["sha256"]:
            raise ValueError(f"Split file differs from the manifest or tokenizer audit: {path}")
        if stats["articles"] != record["article_count"] or stats["round_trip_passed"] != record["article_count"]:
            raise ValueError(f"Incomplete tokenizer audit for {path}")
        split_records[name] = {
            "file": path.as_posix(),
            "sha256": checksum,
            "ordered_article_ids_sha256": record["ordered_article_ids_sha256"],
            "articles": stats["articles"],
            "text_bytes_utf8": stats["text_bytes_utf8"],
            "content_tokens": stats["content_tokens"],
            "expected_targets_with_eos": stats["expected_targets_with_eos"],
        }

    tokenizer = load_text_tokenizer(tokenizer_path)
    special_ids = config["special_token_ids"]
    if tokenizer.get_vocab_size() != config["vocab_size"] or any(
        tokenizer.token_to_id(name) != token_id for name, token_id in special_ids.items()
    ):
        raise ValueError("Vocabulary or special IDs do not match configuration")
    probe = audit["probes"]["literal_special_tokens"]
    ids = tokenizer.encode(probe["text"], add_special_tokens=False).ids
    if (
        ids != probe["ids"]
        or tokenizer.decode(ids) != probe["decoded"]
        or not set(ids).isdisjoint(special_ids.values())
    ):
        raise ValueError("Tokenizer load behavior does not match the v1 audit")

    manifest = {
        "version": "v1",
        "source": source["source"],
        "selection": {
            "seed": source["selection"]["seed"],
            "raw_sha256": source["output"]["sha256"],
            "details": (ROOT / "wiki-vi-tap-con-nguon.json").as_posix(),
        },
        "cleaning": {
            "script": "data/clean_vi_wikipedia.py",
            "report": (ROOT / "bao-cao-lam-sach.md").as_posix(),
            "cleaned_sha256": split_metadata["input_sha256"],
        },
        "split": {
            "seed": split_metadata["seed"],
            "rule": split_metadata["split_rule"],
            "manifest": split_path.as_posix(),
            "manifest_sha256": split_sha256,
            "exact_overlap_checks": split_metadata["exact_overlap_checks"],
            "files": split_records,
        },
        "tokenizer": {
            "file": tokenizer_path.as_posix(),
            "sha256": tokenizer_sha256,
            "config": (TOKENIZER_DIR / "thong-so-tokenizer-v1.json").as_posix(),
            "algorithm": config["algorithm"],
            "tokenizers_version": config["tokenizers_version"],
            "vocab_size": config["vocab_size"],
            "special_token_ids": special_ids,
            "training_split": "train",
            "training_file_sha256": config["training_input"]["sha256"],
            "encode_special_tokens": True,
        },
        "batch_contract": {"context_length": 128, "target_ignore_index": -100, "padding_side": "right"},
        "audit": {
            "statistics": audit_path.as_posix(),
            "statistics_sha256": digest(audit_bytes),
            "round_trip_passed": audit["total"]["round_trip_passed"],
        },
    }
    # The baseline records the checksum of this CRLF file.
    (ROOT / "manifest-v1.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n"
    )
    print(
        f"v1 verified. Vocab={tokenizer.get_vocab_size():,}. Split article counts:",
        {name: record["articles"] for name, record in split_records.items()},
    )


if __name__ == "__main__":
    main()

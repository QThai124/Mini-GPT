"""Train tokenizer v1 on the checked train split and save its provenance."""

import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer, pre_tokenizers

from vi_tokenizer import MIN_FREQUENCY, SPECIAL_TOKENS, VOCAB_SIZE, train_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=Path("outputs/ngay-2/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ngay-2/tokenizer-v1"))
    args = parser.parse_args()

    manifest_path = args.splits_dir / "manifest-chia-tap.json"
    manifest_bytes = manifest_path.read_bytes()
    train_record = json.loads(manifest_bytes)["splits"]["train"]
    train_path = args.splits_dir / "train.jsonl"
    train_bytes = train_path.read_bytes()
    train_sha256 = hashlib.sha256(train_bytes).hexdigest()
    if train_record["file"] != train_path.name or train_sha256 != train_record["sha256"]:
        raise ValueError("Train split does not match the split manifest")
    articles = [json.loads(line) for line in train_bytes.splitlines()]
    if len(articles) != train_record["article_count"] or [row["id"] for row in articles] != train_record["article_ids"]:
        raise ValueError("Train article count or order does not match the split manifest")

    tokenizer = train_tokenizer(article["text"] for article in articles)
    tokenizer_bytes = (tokenizer.to_str(pretty=True) + "\n").encode("utf-8")
    reloaded = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    vocab_size = reloaded.get_vocab_size()
    special_ids = {token: reloaded.token_to_id(token) for token in SPECIAL_TOKENS}
    expected_ids = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
    if special_ids != expected_ids:
        raise ValueError(f"Unexpected IDs for reserved tokens: {special_ids}")
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if any(reloaded.token_to_id(symbol) is None for symbol in alphabet):
        raise ValueError("Tokenizer is missing one or more initial byte symbols")

    probe = "Tiếng Việt có dấu.\r\nHa\u0300 Nội, Đà Nẵng!"
    encoding = reloaded.encode(probe, add_special_tokens=False)
    decoded = reloaded.decode(encoding.ids)
    if decoded != reloaded.normalizer.normalize_str(probe) or not set(encoding.ids).isdisjoint(special_ids.values()):
        raise ValueError("Tokenizer reload or Vietnamese round-trip check failed")

    config = {
        "version": "v1",
        "algorithm": "byte-level BPE",
        "vocab_size_target": VOCAB_SIZE,
        "vocab_size": vocab_size,
        "min_frequency": MIN_FREQUENCY,
        "initial_byte_alphabet_size": len(alphabet),
        "add_prefix_space": False,
        "normalization": "CRLF and CR to LF, then Unicode NFC",
        "tokenizers_version": tokenizers.__version__,
        "special_token_ids": special_ids,
        "training_input": {
            "split": "train",
            "file": train_path.name,
            "article_count": len(articles),
            "sha256": train_sha256,
            "ordered_article_ids_sha256": train_record["ordered_article_ids_sha256"],
            "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        },
        "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "reload_probe": {"text": probe, "ids": encoding.ids, "decoded": decoded},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tokenizer.json").write_bytes(tokenizer_bytes)
    (args.output_dir / "thong-so-tokenizer-v1.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"v1: trained on {len(articles):,} train articles. Vocab: {vocab_size:,}. IDs: {special_ids}.")
    print(f"Tokenizer SHA-256: {config['tokenizer_sha256']}")


if __name__ == "__main__":
    main()

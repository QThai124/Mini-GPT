"""Train the day-one tokenizer and export a batch for interface testing."""

import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
import torch
from tokenizers import Tokenizer

from vi_tokenizer import SPECIAL_TOKENS, encode_document, train_tokenizer

CONTEXT_LENGTH = 128
HOLDOUT_COUNT = 3
SPLIT_SEED = 42
IGNORE_INDEX = -100


def make_batch(articles, tokenizer, special_ids):
    encoded = [(article, encode_document(tokenizer, article["text"], special_ids)) for article in articles]
    full_article, full_ids = max(encoded, key=lambda item: len(item[1]))
    if len(full_ids) <= CONTEXT_LENGTH + 1:
        raise ValueError("The held-out articles do not contain a full non-terminal window")

    for tail_article, tail_ids in encoded:
        tail_start = ((len(tail_ids) - 2) // CONTEXT_LENGTH) * CONTEXT_LENGTH
        if len(tail_ids) - tail_start < CONTEXT_LENGTH + 1:
            break
    else:
        raise ValueError("The held-out articles do not contain a padded terminal window")

    inputs, targets, windows = [], [], []
    for article, ids, start in ((full_article, full_ids, 0), (tail_article, tail_ids, tail_start)):
        window = ids[start:start + CONTEXT_LENGTH + 1]
        count = len(window) - 1
        pad_count = CONTEXT_LENGTH - count
        inputs.append(window[:-1] + [special_ids["<pad>"]] * pad_count)
        targets.append(window[1:] + [IGNORE_INDEX] * pad_count)
        windows.append({
            "article_id": article["id"],
            "title": article["title"],
            "url": article["url"],
            "window_start": start,
            "scored_targets": count,
            "padding_positions": pad_count,
            "ends_with_eos_target": window[-1] == special_ids["<eos>"],
        })
    return {
        "input_ids": torch.tensor(inputs, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
    }, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("outputs/ngay-1/wiki-vi-mau-tho.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ngay-1/tokenizer-thu"))
    args = parser.parse_args()

    raw_corpus = args.corpus.read_bytes()
    articles = [json.loads(line) for line in raw_corpus.splitlines()]
    if len({article["id"] for article in articles}) != len(articles) or len(articles) <= HOLDOUT_COUNT:
        raise ValueError("Need unique article IDs and enough articles for the trial holdout")
    articles.sort(key=lambda article: hashlib.sha256(f"{SPLIT_SEED}:{article['id']}".encode()).digest())
    held_out = articles[:HOLDOUT_COUNT]
    train = articles[HOLDOUT_COUNT:]

    tokenizer = train_tokenizer(article["text"] for article in train)
    tokenizer_json = tokenizer.to_str(pretty=True) + "\n"
    tokenizer = Tokenizer.from_str(tokenizer_json)
    special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    if None in special_ids.values() or len(set(special_ids.values())) != len(SPECIAL_TOKENS):
        raise ValueError("Tokenizer must have three distinct reserved IDs")
    probe = "Tiếng Việt có dấu.\r\nHa\u0300 Nô\u0323i, Đà Nẵng!"
    encode_document(tokenizer, probe, special_ids)
    batch, windows = make_batch(held_out, tokenizer, special_ids)
    vocab_size = tokenizer.get_vocab_size()
    x, y = batch["input_ids"], batch["targets"]
    valid = y != IGNORE_INDEX
    if not (torch.all((0 <= x) & (x < vocab_size)) and torch.all((0 <= y[valid]) & (y[valid] < vocab_size))):
        raise ValueError("Batch contains an ID outside the tokenizer vocabulary")
    if not torch.equal(x == special_ids["<pad>"], ~valid):
        raise ValueError("Input padding and ignored targets are misaligned")

    metadata = {
        "version": "trial-day-1",
        "purpose": "Kiểm tra interface. Dữ liệu và tokenizer v1 sẽ được chốt riêng ở ngày 2.",
        "algorithm": "byte-level BPE",
        "normalization": "CRLF and CR to LF, then Unicode NFC",
        "add_prefix_space": False,
        "tokenizers_version": tokenizers.__version__,
        "torch_version": torch.__version__,
        "vocab_size": vocab_size,
        "special_token_ids": special_ids,
        "batch_shape": list(x.shape),
        "dtype": str(x.dtype),
        "ignore_index": IGNORE_INDEX,
        "scored_targets": int(valid.sum()),
        "windows": windows,
        "split_seed": SPLIT_SEED,
        "trial_train_ids": [article["id"] for article in train],
        "trial_holdout_ids": [article["id"] for article in held_out],
        "corpus_sha256": hashlib.sha256(raw_corpus).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_json.encode("utf-8")).hexdigest(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tokenizer.json").write_bytes(tokenizer_json.encode("utf-8"))
    (args.output_dir / "batch-mau.json").write_text(
        json.dumps({name: tensor.tolist() for name, tensor in batch.items()}, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "thong-so-thu.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {metadata['version']}: vocab_size={vocab_size}, special_ids={special_ids}")
    print(f"Batch shape={tuple(x.shape)}, dtype={x.dtype}, scored_targets={int(valid.sum())}")


if __name__ == "__main__":
    main()

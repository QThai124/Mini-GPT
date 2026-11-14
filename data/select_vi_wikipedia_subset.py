"""Select a repeatable raw Wikipedia subset for day-two preprocessing."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

from sample_vi_wikipedia import CONFIG, FIELDS, REPOSITORY, REVISION

SEED = 42
SHARD_COUNT = 4
CANDIDATES_PER_SHARD = 1_024
TRAIN_SHARE = 0.90
TARGET_TRAIN_TOKENS = 2_000_000


def read_candidates():
    fs = HfFileSystem(token=False)
    candidates = []
    counts = {}
    for index in range(SHARD_COUNT):
        shard = f"{CONFIG}/train-{index:05d}-of-{SHARD_COUNT:05d}.parquet"
        with fs.open(f"datasets/{REPOSITORY}@{REVISION}/{shard}", "rb") as source:
            parquet = pq.ParquetFile(source)
            batch = next(parquet.iter_batches(batch_size=CANDIDATES_PER_SHARD, columns=list(FIELDS)))
            rows = batch.to_pylist()
        eligible = [row for row in rows if all(row[field] for field in FIELDS)]
        candidates.extend((shard, row) for row in eligible)
        counts[shard] = {"rows_read": len(rows), "eligible_rows": len(eligible)}
        print(f"Read {len(rows):,} rows from {shard}", flush=True)
    return candidates, counts


def sample_rank(article_id):
    return hashlib.sha256(f"sample:{SEED}:{article_id}".encode("utf-8")).digest()


def select_rows(candidates, byte_budget):
    candidates.sort(key=lambda entry: sample_rank(entry[1]["id"]))
    selected = []
    text_bytes = 0
    for shard, row in candidates:
        selected.append((shard, row))
        text_bytes += len(row["text"].encode("utf-8"))
        if text_bytes >= byte_budget:
            return selected, text_bytes
    raise ValueError(f"Candidate pool has {text_bytes:,} text bytes, below the {byte_budget:,}-byte budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-corpus", type=Path, default=Path("outputs/ngay-1/wiki-vi-mau-tho.jsonl"))
    parser.add_argument("--trial-tokenizer", type=Path, default=Path("outputs/ngay-1/tokenizer-thu/tokenizer.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ngay-2"))
    args = parser.parse_args()

    trial_corpus = args.trial_corpus.read_bytes()
    trial_tokenizer = args.trial_tokenizer.read_bytes()
    tokenizer = Tokenizer.from_str(trial_tokenizer.decode("utf-8"))
    trial_texts = [json.loads(line)["text"] for line in trial_corpus.splitlines()]
    trial_token_count = sum(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in trial_texts)
    trial_text_bytes = sum(len(text.encode("utf-8")) for text in trial_texts)
    bytes_per_token = trial_text_bytes / trial_token_count
    byte_budget = math.ceil(TARGET_TRAIN_TOKENS / TRAIN_SHARE * bytes_per_token)

    candidates, shard_counts = read_candidates()
    selected, text_bytes = select_rows(candidates, byte_budget)
    selected_counts = Counter(shard for shard, _ in selected)
    rows = [row for _, row in selected]
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    trial_encoded_tokens = sum(len(tokenizer.encode(row["text"], add_special_tokens=False).ids) for row in rows)

    repo_url = f"https://huggingface.co/datasets/{REPOSITORY}"
    manifest = {
        "stage": "Tập con thô trước làm sạch và chia tập của dự án",
        "source": {
            "repository": REPOSITORY,
            "config": CONFIG,
            "split": "train",
            "revision": REVISION,
            "revision_url": f"{repo_url}/commit/{REVISION}",
            "dataset_card": repo_url,
            "dataset_card_license_tags": ["cc-by-sa-3.0", "gfdl"],
            "attribution": "Người đóng góp Wikipedia tiếng Việt. Trường url trong từng dòng trỏ tới bài nguồn.",
        },
        "selection": {
            "seed": SEED,
            "candidate_rule": f"Đọc tối đa {CANDIDATES_PER_SHARD} dòng đầu mỗi shard và giữ dòng có đủ id, url, title, text.",
            "order": "SHA-256 của chuỗi UTF-8 sample:42:<id>, tăng dần theo digest.",
            "stop_rule": "Lấy theo thứ tự hash đến bài đầu tiên làm tổng byte UTF-8 của trường text đạt ngân sách.",
            "project_split_note": "Ngày 2 chia tập sau làm sạch và loại trùng. Dùng hash độc lập với bước lấy mẫu.",
            "shards": {
                shard: {**counts, "selected_rows": selected_counts[shard]}
                for shard, counts in shard_counts.items()
            },
        },
        "size_estimate": {
            "target_train_tokens": TARGET_TRAIN_TOKENS,
            "assumed_train_text_share": TRAIN_SHARE,
            "trial_corpus_sha256": hashlib.sha256(trial_corpus).hexdigest(),
            "trial_tokenizer_sha256": hashlib.sha256(trial_tokenizer).hexdigest(),
            "trial_corpus_text_bytes": trial_text_bytes,
            "trial_corpus_token_count": trial_token_count,
            "calibration_bytes_per_token": bytes_per_token,
            "text_byte_budget": byte_budget,
            "raw_subset_tokens_with_trial_tokenizer": trial_encoded_tokens,
            "estimated_train_tokens_before_cleaning": round(TRAIN_SHARE * trial_encoded_tokens),
            "note": "Ước lượng trước làm sạch, loại trùng và tokenizer v1. Đo lại token thực tế sau khi chốt dữ liệu.",
        },
        "output": {
            "file": "wiki-vi-tap-con-tho.jsonl",
            "row_count": len(rows),
            "unique_article_ids": len({row["id"] for row in rows}),
            "text_bytes": text_bytes,
            "file_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "article_ids_in_file_order": [row["id"] for row in rows],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "wiki-vi-tap-con-tho.jsonl").write_bytes(raw)
    (args.output_dir / "wiki-vi-tap-con-nguon.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected {len(rows):,} rows, {text_bytes:,} UTF-8 text bytes, SHA-256 {manifest['output']['sha256']}")
    print(f"Estimated train tokens before cleaning: {manifest['size_estimate']['estimated_train_tokens_before_cleaning']:,}")


if __name__ == "__main__":
    main()

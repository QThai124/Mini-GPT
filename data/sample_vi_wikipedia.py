"""Create a raw, reproducible Wikipedia sample for pipeline development."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPOSITORY = "wikimedia/wikipedia"
CONFIG = "20231101.vi"
REVISION = "859a94672c6c0a0cfd1c19c5506d02e0e4604cda"
SHARD = f"{CONFIG}/train-00000-of-00004.parquet"
FIELDS = ("id", "url", "title", "text")
POOL_SIZE = 512
PER_GROUP = 10
MARKUP = re.compile(r"\{\{[^{}\n]+|\{\||<\s*(?:ref|gallery)\b", re.IGNORECASE)


def collect_sample():
    fs = HfFileSystem(token=False)
    with fs.open(f"datasets/{REPOSITORY}@{REVISION}/{SHARD}", "rb") as source:
        parquet = pq.ParquetFile(source)
        candidates = next(parquet.iter_batches(batch_size=POOL_SIZE, columns=list(FIELDS))).to_pylist()

    criteria = (
        ("Bài ngắn (≤ 2.000 ký tự)", lambda text: len(text) <= 2_000),
        ("Bài dài (≥ 10.000 ký tự)", lambda text: len(text) >= 10_000),
        ("Bài có dấu hiệu markup", lambda text: MARKUP.search(text) is not None),
    )
    groups = {}
    chosen_ids = set()
    for label, matches in criteria:
        selected = []
        for row in candidates:
            if row["id"] in chosen_ids or not all(row[field] for field in FIELDS):
                continue
            if matches(row["text"]):
                selected.append(row)
                chosen_ids.add(row["id"])
                if len(selected) == PER_GROUP:
                    break
        if len(selected) != PER_GROUP:
            raise RuntimeError(f"{label}: only {len(selected)} matching articles in the source batch")
        groups[label] = selected
    return groups, len(candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ngay-1"))
    args = parser.parse_args()
    groups, scanned = collect_sample()
    rows = [row for group in groups.values() for row in group]
    corpus = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    digest = hashlib.sha256(corpus).hexdigest()
    markup_count = sum(MARKUP.search(row["text"]) is not None for row in rows)
    non_nfc_count = sum(not unicodedata.is_normalized("NFC", row["text"]) for row in rows)
    base_url = f"https://huggingface.co/datasets/{REPOSITORY}"
    lines = [
        "# Mẫu thô Wikipedia tiếng Việt",
        "",
        f"- Nguồn gồm `{REPOSITORY}`, cấu hình `{CONFIG}`, split `train` của kho nguồn.",
        f"- Revision đã ghim là [`{REVISION}`]({base_url}/commit/{REVISION}).",
        f"- Tệp nguồn là [`{SHARD}`]({base_url}/blob/{REVISION}/{SHARD}).",
        f"- Tệp mẫu `wiki-vi-mau-tho.jsonl` chứa {len(rows)} bài và {len(corpus):,} byte UTF-8.",
        f"- SHA-256 của tệp mẫu là `{digest}`.",
        "- Các trường gồm `id`, `url`, `title`, `text`. Nội dung `text` giữ nguyên từ Parquet. URL từng bài dùng để truy nguồn và ghi công.",
        f"- Dataset card ghi CC BY-SA 3.0 và GFDL. [Thông tin bộ dữ liệu]({base_url}).",
        "",
        f"Duyệt {scanned} bản ghi đầu của shard đầu tiên và lấy {PER_GROUP} bài đầu khớp mỗi nhóm theo thứ tự bên dưới. Một ID chỉ xuất hiện một lần. Đây là mẫu có chủ đích để kiểm tra pipeline. Nhãn `train` bên trên là nhãn của kho nguồn. Việc chia tập cho dự án sẽ thực hiện ở ngày 2.",
        "",
        "| Nhóm dùng để chọn | Số bài | Khoảng ký tự | Ví dụ để mở kiểm tra |",
        "|---|---:|---:|---|",
    ]
    for label, group in groups.items():
        lengths = [len(row["text"]) for row in group]
        example = group[0]
        title = example["title"].replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")
        lines.append(
            f"| {label} | {len(group)} | {min(lengths):,}–{max(lengths):,} | "
            f"[{title}]({example['url']}) (ID `{example['id']}`) |"
        )
    lines.extend(
        [
            "",
            f"Kiểm tra trên toàn mẫu phát hiện {markup_count}/{len(rows)} bài có ít nhất một dấu hiệu template, bảng hoặc thẻ wiki và {non_nfc_count}/{len(rows)} bài có văn bản ngoài NFC. Các dấu hiệu này dùng để chọn trường hợp cần xem khi làm sạch.",
            "",
            "Chạy lại từ thư mục dự án với `huggingface-hub` và `pyarrow` đã cài trong `.venv`.",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe .\\data\\sample_vi_wikipedia.py",
            "```",
            "",
        ]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "wiki-vi-mau-tho.jsonl").write_bytes(corpus)
    (args.output_dir / "wiki-vi-mau-tho-nguon.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(rows)} raw articles ({len(corpus):,} bytes, SHA-256 {digest})")
    print(f"Markup indicators: {markup_count}. Non-NFC text: {non_nfc_count}.")


if __name__ == "__main__":
    main()

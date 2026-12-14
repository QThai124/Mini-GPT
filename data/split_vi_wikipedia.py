"""Deduplicate and split the cleaned Wikipedia corpus by article ID."""

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path

SEED = 42


def normalize_for_comparison(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    return digest(normalize_for_comparison(text).encode("utf-8"))


def deduplicate(articles):
    seen_ids = set()
    first_id_by_hash = {}
    unique = []
    removed = []
    for article in articles:
        article_id = article["id"]
        if article_id in seen_ids:
            removed.append({"id": article_id, "reason": "duplicate_id", "first_id": article_id})
            continue
        seen_ids.add(article_id)
        content_hash = text_hash(article["text"])
        if content_hash in first_id_by_hash:
            removed.append({"id": article_id, "reason": "duplicate_text", "first_id": first_id_by_hash[content_hash]})
            continue
        first_id_by_hash[content_hash] = article_id
        unique.append(article)
    return unique, removed


def split_rank(article):
    return hashlib.sha256(f"split:{SEED}:{article['id']}".encode("utf-8")).digest()


def review_repeated_templates(splits):
    groups = defaultdict(list)
    for name, articles in splits.items():
        for article in articles:
            title, text = article["title"], article["text"]
            if len(text) < 250 and title in text:
                pattern = normalize_for_comparison(text.replace(title, "<tiêu đề>"))
                groups[pattern].append({"split": name, "id": article["id"], "title": title, "url": article["url"]})
    shared = [group for group in groups.values() if len({item["split"] for item in group}) > 1]
    examples = []
    for group in sorted(shared, key=len, reverse=True)[:3]:
        examples.append(
            {
                "articles_with_same_template": len(group),
                "examples": [
                    next(item for item in group if item["split"] == name)
                    for name in splits
                    if any(item["split"] == name for item in group)
                ],
            }
        )
    return {
        "method": "So khung bài dưới 250 ký tự sau khi thay tiêu đề trong text bằng một ký hiệu chung.",
        "templates_present_across_splits": len(shared),
        "examples": examples,
        "interpretation": "Các bài có thể dùng chung mẫu câu và vẫn mô tả thực thể khác nhau. Kiểm tra này chỉ tìm mẫu lặp trong bài ngắn.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/ngay-2/wiki-vi-tap-con-sach.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ngay-2/splits"))
    args = parser.parse_args()

    raw = args.input.read_bytes()
    articles = [json.loads(line) for line in raw.splitlines()]
    unique, removed = deduplicate(articles)
    ordered = sorted(unique, key=split_rank)
    count = len(ordered)
    train_end, val_end = count * 90 // 100, count * 95 // 100
    splits = {"train": ordered[:train_end], "val": ordered[train_end:val_end], "test": ordered[val_end:]}
    if not all(splits.values()):
        raise ValueError("The input must contain enough distinct articles for three nonempty splits")

    ids = {name: {row["id"] for row in rows} for name, rows in splits.items()}
    hashes = {name: {text_hash(row["text"]) for row in rows} for name, rows in splits.items()}
    overlap = {
        f"{left}/{right}": {
            "shared_ids": len(ids[left] & ids[right]),
            "shared_text_hashes": len(hashes[left] & hashes[right]),
        }
        for left, right in combinations(splits, 2)
    }
    if any(any(pair.values()) for pair in overlap.values()):
        raise ValueError("The article splits overlap by ID or normalized text")

    manifest = {
        "input_file": args.input.name,
        "input_sha256": digest(raw),
        "input_articles": len(articles),
        "deduplication": {
            "rule": "Giữ bài đầu tiên theo thứ tự corpus đã làm sạch. So ID và SHA-256 của nội dung sau NFC và gộp khoảng trắng.",
            "removed_duplicate_ids": sum(row["reason"] == "duplicate_id" for row in removed),
            "removed_duplicate_texts": sum(row["reason"] == "duplicate_text" for row in removed),
            "removed_articles": removed,
        },
        "seed": SEED,
        "split_rule": "Xếp toàn bài theo SHA-256 của split:42:<id>, cắt tại 90% và 95% số bài, làm tròn xuống.",
        "exact_overlap_checks": overlap,
        "repeated_template_review": review_repeated_templates(splits),
        "splits": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        filename = f"{name}.jsonl"
        output = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        article_ids = [row["id"] for row in rows]
        manifest["splits"][name] = {
            "file": filename,
            "article_count": len(rows),
            "article_share": len(rows) / count,
            "text_bytes": sum(len(row["text"].encode("utf-8")) for row in rows),
            "sha256": digest(output),
            "ordered_article_ids_sha256": digest("\n".join(article_ids).encode("utf-8")),
            "article_ids": article_ids,
        }
        (args.output_dir / filename).write_bytes(output)
        print(f"{name}: {len(rows):,} articles, {manifest['splits'][name]['text_bytes']:,} text bytes")
    # Preserve the v1 manifest checksum on every operating system.
    (args.output_dir / "manifest-chia-tap.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n"
    )
    print(f"Removed {len(removed):,} duplicate articles. No exact overlap among the splits.")


if __name__ == "__main__":
    main()

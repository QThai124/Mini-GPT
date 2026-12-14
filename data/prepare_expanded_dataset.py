"""Build v3 from pinned Wikipedia shards without modifying historical datasets."""

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
import shutil
import unicodedata

from .clean_vi_wikipedia import clean_text, RESIDUAL_WIKI
from .vi_tokenizer import load_text_tokenizer, encode_document

SEED = 1729
END_SECTIONS = {"tham khảo", "chú thích", "liên kết ngoài", "xem thêm", "tài liệu tham khảo", "nguồn tham khảo"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def paragraphs(text):
    return [x.strip() for x in text.splitlines() if x.strip()]


def clean_prose(raw):
    text, _ = clean_text(raw)
    kept, seen, size = [], set(), 0
    for line in paragraphs(text):
        if normalized(line).strip(" =:") in END_SECTIONS:
            break
        key = normalized(line)
        if key in seen or RESIDUAL_WIKI.search(line):
            continue
        if len(line) >= 100 and sum(c.isalpha() for c in line) / len(line) < 0.55:
            continue
        if size + len(line) > 50000:
            break
        seen.add(key)
        kept.append(line)
        size += len(line)
    text = "\n\n".join(kept)
    if len(text) < 1200 or sum(len(p) >= 100 for p in kept) < 3:
        return None
    if sum(c.isalpha() for c in text) / len(text) < 0.55:
        return None
    if sum(c.isdigit() for c in text) / len(text) > 0.2:
        return None
    return text


def paragraph_hashes(text):
    return {digest(normalized(p).encode()) for p in paragraphs(text) if len(p) >= 160}


def split_connected(rows):
    """Remove ubiquitous paragraphs; co-locate all remaining shared long paragraphs."""
    occurrences = defaultdict(list)
    for i, row in enumerate(rows):
        for key in paragraph_hashes(row["text"]):
            occurrences[key].append(i)
    ubiquitous = {key for key, indexes in occurrences.items() if len(indexes) > 20}
    for row in rows:
        row["text"] = "\n\n".join(
            p for p in paragraphs(row["text"]) if digest(normalized(p).encode()) not in ubiquitous
        )
    rows = [r for r in rows if len(r["text"]) >= 1200 and sum(len(p) >= 100 for p in paragraphs(r["text"])) >= 3]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        x, y = find(a), find(b)
        if x != y:
            parent[max(x, y)] = min(x, y)

    owners = {}
    for i, row in enumerate(rows):
        # Leading paragraph templates additionally group title/number substitutions.
        lead = normalized(paragraphs(row["text"])[0]).replace(normalized(row["title"]), "<title>")
        lead = re.sub(r"\d+", "#", lead)
        keys = paragraph_hashes(row["text"]) | {"body:" + digest(normalized(row["text"]).encode())}
        if 160 <= len(lead) <= 600:
            keys.add("lead:" + digest(lead.encode()))
        for key in keys:
            if key in owners:
                union(i, owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    result = {"train": [], "val": [], "test": []}
    membership = []
    for group in groups.values():
        key = min(str(r["id"]) for r in group)
        rank = int(digest(f"v3-split:{SEED}:{key}".encode())[:12], 16) % 1000
        split = "test" if rank < 20 else "val" if rank < 40 else "train"
        result[split].extend(group)
        membership.append({"key": key, "split": split, "articles": len(group)})
    for split in result:
        result[split].sort(key=lambda r: digest(f"v3-order:{SEED}:{r['id']}".encode()))
    sets = {name: set().union(*(paragraph_hashes(r["text"]) for r in part)) for name, part in result.items()}
    assert all(not sets[a] & sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    return result, {
        "groups": membership,
        "ubiquitous_paragraphs_removed": len(ubiquitous),
        "shared_normalized_paragraphs_ge160_across_splits": 0,
        "largest_group_articles": max(map(len, groups.values()), default=0),
    }


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("runs/wiki-shards-v3"))
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/v3-expanded"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    old_manifest = json.loads((args.old_root / "outputs/v2-grouped/manifest.json").read_text())
    excluded = set()
    old_paragraphs = set()
    for record in old_manifest["split"]["files"].values():
        for line in (args.old_root / record["file"]).read_text().splitlines():
            article = json.loads(line)
            excluded.add(str(article["id"]))
            old_paragraphs.update(paragraph_hashes(article["text"]))
    design = {
        "source": json.loads((args.shards / "source.json").read_text()),
        "seed": SEED,
        "candidate_pool": "30,000 lowest SHA256(id) eligible articles across all four complete shards",
        "text_byte_budget": 160000000,
        "split_rule": "paragraph-connected groups, SHA256 group key;96/2/2 target",
        "excluded_v2_ids": len(excluded),
        "excluded_v2_paragraph_hashes": len(old_paragraphs),
        "filters": {
            "min_chars": 1200,
            "max_chars": 50000,
            "min_long_paragraphs": 3,
            "long_paragraph_chars": 100,
            "min_alpha_ratio": 0.55,
            "max_digit_ratio": 0.2,
            "reference_tail_removed": True,
        },
        "tokenizer": "frozen v2 train tokenizer; all v2 article IDs excluded from v3",
        "contexts": [128, 256],
        "test_policy": "Do not evaluate test before model/config selection lock",
    }
    (args.output / "design.json").write_text(json.dumps(design, indent=2))
    pool = []
    counts = Counter()
    seen_ids = set()
    for shard in sorted(args.shards.glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1024, columns=["id", "url", "title", "text"]):
            for row in batch.to_pylist():
                counts["scanned"] += 1
                if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "url", "title", "text")):
                    counts["invalid"] += 1
                    continue
                if row["id"] in excluded or row["id"] in seen_ids:
                    counts["old_or_duplicate_id"] += 1
                    continue
                seen_ids.add(row["id"])
                if len(row["text"]) < 1200:
                    counts["short_raw"] += 1
                    continue
                rank = int(digest(f"v3-select:{SEED}:{row['id']}".encode()), 16)
                if len(pool) >= 30000 and rank >= -pool[0][0]:
                    continue
                cleaned = clean_prose(row["text"])
                if cleaned is None:
                    counts["filtered"] += 1
                    continue
                if paragraph_hashes(cleaned) & old_paragraphs:
                    counts["shared_v2_paragraph"] += 1
                    continue
                row["text"] = cleaned
                if len(pool) == 30000:
                    heapq.heapreplace(pool, (-rank, row["id"], row))
                else:
                    heapq.heappush(pool, (-rank, row["id"], row))
        print(shard.name, "scanned", counts["scanned"], "pool", len(pool), flush=True)
    selected = []
    size = 0
    seen_text = set()
    for _, _, row in sorted(pool, key=lambda item: -item[0]):
        key = digest(normalized(row["text"]).encode())
        if key in seen_text:
            continue
        seen_text.add(key)
        selected.append(row)
        size += len(row["text"].encode())
        if size >= 160000000:
            break
    splits, audit = split_connected(selected)
    assert all(splits.values())
    assert audit["largest_group_articles"] < len(selected) * 0.1
    tokenizer_path = args.output / "tokenizer/tokenizer.json"
    tokenizer_path.parent.mkdir()
    shutil.copyfile(args.old_root / old_manifest["tokenizer"]["file"], tokenizer_path)
    tok = load_text_tokenizer(tokenizer_path)
    special = old_manifest["tokenizer"]["special_token_ids"]
    files = {}
    (args.output / "splits").mkdir()
    for name, rows in splits.items():
        assert not {r['id'] for r in rows} & excluded
        path = args.output / f"splits/{name}.jsonl"
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        path.write_bytes(raw)
        targets = sum(len(encode_document(tok, r["text"], special)) - 1 for r in rows)
        files[name] = {
            "file": path.as_posix(),
            "sha256": digest(raw),
            "articles": len(rows),
            "text_bytes_utf8": sum(len(r['text'].encode()) for r in rows),
            "expected_targets_with_eos": targets,
        }
        print(name, files[name], flush=True)
    audit.update(counts=dict(counts), selected_before_paragraph_filter=len(selected), v2_overlap_ids=0)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2))
    for context in (128, 256):
        manifest = {
            "version": f"v3-expanded-c{context}",
            "source": old_manifest["source"],
            "selection": design,
            "split": {"seed": SEED, "files": files, "audit": "audit.json"},
            "tokenizer": {
                **old_manifest["tokenizer"],
                "file": tokenizer_path.as_posix(),
                "training_split": "v2-grouped train (frozen); v3 disjoint article IDs",
            },
            "batch_contract": {"context_length": context, "target_ignore_index": -100, "padding_side": "right"},
        }
        (args.output / f"manifest-{context}.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
        )
    print("DATASET_READY", flush=True)


if __name__ == "__main__":
    main()

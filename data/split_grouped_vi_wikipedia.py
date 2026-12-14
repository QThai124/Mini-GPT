"""Create a separate v2 split that keeps repeated short-article templates together.

Run from the repository root with python -m data.split_grouped_vi_wikipedia.
This creates splits, not a ready-to-train dataset: its tokenizer and baseline
must be rebuilt using the new train split.
"""

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .split_vi_wikipedia import (
    deduplicate,
    digest,
    normalize_for_comparison,
    review_repeated_templates,
    text_hash,
)

SPLIT_SHARES = {"train": 0.90, "val": 0.05, "test": 0.05}
MAX_TEMPLATE_CHARS = 250


def group_key(article):
    """Match A's short-template check, also normalizing Unicode in titles."""
    title = unicodedata.normalize("NFC", article["title"])
    text = unicodedata.normalize("NFC", article["text"])
    if len(text) < MAX_TEMPLATE_CHARS and title in text:
        template = normalize_for_comparison(text.replace(title, "<tiêu đề>"))
        return "template:" + text_hash(template)
    return "article:" + text_hash(text)


def stable_rank(value, seed):
    return hashlib.sha256(f"grouped:{seed}:{value}".encode("utf-8")).digest()


def validate_articles(articles):
    for index, article in enumerate(articles):
        for field in ("id", "title", "text", "url"):
            if not isinstance(article.get(field), str) or not article[field].strip():
                raise ValueError(f"Article {index}: {field} must be a nonempty string")


def grouped_split(articles, seed=42):
    """Allocate whole groups, balancing article counts and UTF-8 text bytes.

    Larger groups go first; ties use seeded hashes. Ratios are targets, not
    guarantees: a group is never broken to make the percentages exact.
    """
    validate_articles(articles)
    groups = defaultdict(list)
    for article in articles:
        groups[group_key(article)].append(article)
    if len(groups) < 3:
        raise ValueError("At least three independent groups are needed for nonempty train/val/test")

    sizes = {key: (len(rows), sum(len(row["text"].encode("utf-8")) for row in rows)) for key, rows in groups.items()}
    total_count = len(articles)
    total_bytes = sum(size[1] for size in sizes.values())
    ordered = sorted(
        groups, key=lambda key: (-max(sizes[key][0] / total_count, sizes[key][1] / total_bytes), stable_rank(key, seed))
    )
    assigned = {name: [] for name in SPLIT_SHARES}
    totals = {name: [0, 0] for name in SPLIT_SHARES}
    membership = {}

    for index, key in enumerate(ordered):
        count, byte_count = sizes[key]
        empty = [name for name in SPLIT_SHARES if not assigned[name]]
        # Reserve the final groups for any still-empty evaluation split.
        choices = empty if len(ordered) - index == len(empty) else list(SPLIT_SHARES)

        def allocation_cost(destination):
            # Relative target error gives a 5% holdout enough priority while
            # long documents are still available; total-normalized error would
            # fill train first and leave only short stubs for validation/test.
            return sum(
                ((totals[name][0] + (count if name == destination else 0)) / (total_count * share) - 1) ** 2
                + ((totals[name][1] + (byte_count if name == destination else 0)) / (total_bytes * share) - 1) ** 2
                for name, share in SPLIT_SHARES.items()
            )

        destination = min(choices, key=lambda name: (allocation_cost(name), stable_rank(key + name, seed)))
        assigned[destination].extend(groups[key])
        totals[destination][0] += count
        totals[destination][1] += byte_count
        membership[key] = destination

    for rows in assigned.values():
        rows.sort(key=lambda row: stable_rank(row["id"], seed))
    group_records = [
        {
            "key": key,
            "split": membership[key],
            "article_count": sizes[key][0],
            "text_bytes": sizes[key][1],
            "article_ids": sorted(row["id"] for row in groups[key]),
        }
        for key in sorted(groups)
    ]
    return assigned, group_records


def audit_splits(splits):
    """Fail closed on shared IDs, exact text, or recognized template groups."""
    keys = {name: {group_key(row) for row in rows} for name, rows in splits.items()}
    ids = {name: {row["id"] for row in rows} for name, rows in splits.items()}
    hashes = {name: {text_hash(row["text"]) for row in rows} for name, rows in splits.items()}
    overlaps = {
        f"{left}/{right}": {
            "shared_ids": len(ids[left] & ids[right]),
            "shared_text_hashes": len(hashes[left] & hashes[right]),
            "shared_groups": len(keys[left] & keys[right]),
        }
        for left, right in combinations(splits, 2)
    }
    legacy_review = review_repeated_templates(splits)
    if any(any(record.values()) for record in overlaps.values()) or legacy_review["templates_present_across_splits"]:
        raise ValueError("Cross-split overlap detected; no output should be published")
    return overlaps, legacy_review


def read_source(input_path, v1_splits_dir, reference_path, source_path):
    """Require the same cleaned corpus as v1; optionally recover it from its splits."""
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if input_path is not None:
        raw = input_path.read_bytes()
    else:
        source = json.loads(source_path.read_text(encoding="utf-8"))
        articles = {}
        for name, record in reference["splits"].items():
            split_bytes = (v1_splits_dir / record["file"]).read_bytes()
            if digest(split_bytes) != record["sha256"]:
                raise ValueError(f"The supplied v1 {name} split has the wrong checksum")
            for line in split_bytes.splitlines():
                row = json.loads(line)
                if row["id"] in articles:
                    raise ValueError("Duplicate article ID in supplied v1 splits")
                articles[row["id"]] = row
        # v1 splits keep complete articles. Recover their original corpus order.
        ordered = [
            articles.pop(article_id)
            for article_id in source["output"]["article_ids_in_file_order"]
            if article_id in articles
        ]
        if articles:
            raise ValueError("The v1 splits contain IDs absent from the source manifest")
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered).encode("utf-8")
    if digest(raw) != reference["input_sha256"]:
        raise ValueError("Cleaned corpus checksum differs from v1; use the original corpus, not a new sample")
    return raw


def create_splits(raw, output_dir, seed=42):
    """Write only to a fresh directory, so v1 artifacts cannot be overwritten."""
    articles = [json.loads(line) for line in raw.splitlines()]
    validate_articles(articles)
    # Canonical input order makes duplicate retention deterministic as well.
    unique, removed = deduplicate(sorted(articles, key=lambda row: (row["id"], row["text"], row["title"], row["url"])))
    splits, groups = grouped_split(unique, seed)
    overlaps, legacy_review = audit_splits(splits)
    if sum(map(len, splits.values())) != len(unique):
        raise ValueError("Articles were lost or repeated during assignment")
    total_bytes = sum(len(row["text"].encode("utf-8")) for row in unique)
    manifest = {
        "version": "v2-grouped",
        "status": "splits_only_requires_new_tokenizer_and_baseline",
        "input_sha256": digest(raw),
        "input_articles": len(articles),
        "seed": seed,
        "split_rule": "Whole short-template groups; greedy balance of relative article and UTF-8 byte target errors",
        "target_shares": SPLIT_SHARES,
        "group_rule": {
            "maximum_text_length_exclusive": MAX_TEMPLATE_CHARS,
            "normalization": "NFC; literal title replacement; collapse whitespace",
            "scope": "Exact normalized templates of short articles; not semantic near-duplicate detection",
        },
        "deduplication": {"removed_articles": removed},
        "exact_overlap_checks": overlaps,
        "repeated_template_review": legacy_review,
        "groups": groups,
        "splits": {},
    }
    encoded = {}
    for name, rows in splits.items():
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        article_ids = [row["id"] for row in rows]
        byte_count = sum(len(row["text"].encode("utf-8")) for row in rows)
        manifest["splits"][name] = {
            "file": f"{name}.jsonl",
            "article_count": len(rows),
            "article_share": len(rows) / len(unique),
            "text_bytes": byte_count,
            "text_byte_share": byte_count / total_bytes,
            "sha256": digest(data),
            "ordered_article_ids_sha256": digest("\n".join(article_ids).encode("utf-8")),
            "article_ids": article_ids,
        }
        encoded[f"{name}.jsonl"] = data
    encoded["manifest-chia-tap.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # All checks complete before creating the output; an existing run is never replaced.
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, data in encoded.items():
        (output_dir / name).write_bytes(data)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Original cleaned Wikipedia JSONL")
    source.add_argument("--from-v1-splits", type=Path, help="Directory containing all three original v1 JSONL splits")
    parser.add_argument("--reference-manifest", type=Path, default=Path("outputs/ngay-2/splits/manifest-chia-tap.json"))
    parser.add_argument("--source-manifest", type=Path, default=Path("outputs/ngay-2/wiki-vi-tap-con-nguon.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/v2-grouped/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raw = read_source(args.input, args.from_v1_splits, args.reference_manifest, args.source_manifest)
    manifest = create_splits(raw, args.output_dir, args.seed)
    print(
        json.dumps(
            {
                "version": manifest["version"],
                "status": manifest["status"],
                "groups": len(manifest["groups"]),
                "templates_present_across_splits": manifest["repeated_template_review"][
                    "templates_present_across_splits"
                ],
                "articles": {name: item["article_count"] for name, item in manifest["splits"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Scan the pinned Wikipedia shards for the v4 training mix.

``scan`` passes every article through the v3 prose filter, tags its stub type
and its Việt Nam relation, and records which earlier training splits hold it.
An article is protected, and never offered, when it is a held-out article
(same id) or shares a long paragraph or a lead template with one: the held-out
files are the v2 and v3 validation and test splits and the per-group
validation set. Articles that pass the filter, are held by no training split
and are not protected become candidates.

``popularity`` counts, for each candidate, how many other articles of the dump
mention its title. A title of capitalised words counts only as a maximal
capitalised run, so "Thái Bình Dương" is not a mention of "Bình Dương"; a
title with lowercase words ("Chiến tranh Việt Nam", "Bóng đá") counts as the
exact word sequence, with or without its first letter capitalised. A title
with a bracketed qualifier ("Lạc Dương (Hà Nam)") is counted under its bare
name only when that name is two or more capitalised words and no other article
of the dump has it; "Liên kết (phân thớ véc tơ)" would otherwise collect every
use of the common phrase. Mentions are counted only in articles that are not
stubs, so the tens of thousands of template stubs ("... là một xã của Pháp")
do not decide which subjects are central, and only in lines of at least
MIN_LINE characters, so section headings ("Liên kết ngoài") are not mentions.
With ``--ids`` the articles of a JSONL file are counted instead of the
candidates, whatever their scan status.

Inputs are only read; every output is a new file.

  python -m data.wiki_v4_scan scan --shards runs/wiki-shards-v3 --used v3=outputs/v3-expanded/splits/train.jsonl \\
      --held-out outputs/v3-expanded/splits/val.jsonl --out runs/wiki-v4/scan
  python -m data.wiki_v4_scan popularity --shards runs/wiki-shards-v3 --scan runs/wiki-v4/scan --out runs/wiki-v4/popularity.jsonl
  python -m data.wiki_v4_scan popularity --shards runs/wiki-shards-v3 --scan runs/wiki-v4/scan \\
      --ids outputs/v4-wiki-r2/splits/train.jsonl --out runs/wiki-v4/popularity-train.jsonl
"""

import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys

from data.prepare_expanded_dataset import clean_prose, digest, normalized, paragraph_hashes, paragraphs
from data.wiki_inventory import stub_type, vietnam_related
from scripts.analysis.build_wiki_eval import capitalized_runs, word_ngrams

FIELDS = ("id", "url", "title", "text")
QUALIFIER = re.compile(r"\s*\([^()]*\)$")
MAX_PHRASE_WORDS = 6
MIN_LINE = 40


def base_title(title):
    return QUALIFIER.sub("", title).strip()


def lead_key(text, title):
    """The v3 lead template of an article: first paragraph, title and digits masked, 160-600 characters."""
    parts = paragraphs(text)
    if not parts:
        return None
    lead = re.sub(r"\d+", "#", normalized(parts[0]).replace(normalized(title), "<title>"))
    return "lead:" + digest(lead.encode()) if 160 <= len(lead) <= 600 else None


def article_keys(text, title):
    keys = set(paragraph_hashes(text))
    lead = lead_key(text, title)
    if lead:
        keys.add(lead)
    return keys


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wiki_rows(path):
    """Wikipedia rows of a split file; rows of another source (news, stories) are skipped."""
    for row in read_jsonl(path):
        if row.get("source", "wikimedia/wikipedia") == "wikimedia/wikipedia":
            yield row


def protection(paths):
    """Ids and paragraph/lead keys of the held-out files."""
    ids, keys = set(), set()
    for path in paths:
        for row in wiki_rows(path):
            ids.add(str(row.get("article_id", row["id"])))
            if row.get("text"):
                keys |= article_keys(row["text"], row.get("title", ""))
    return ids, keys


def describe(row, used, protected_ids, protected_keys):
    """Inventory entry of one raw article and its cleaned text when it is a candidate."""
    article_id, title, raw = str(row["id"]), row["title"], row["text"]
    entry = {
        "id": article_id,
        "title": title,
        "raw_chars": len(raw),
        "chars": None,
        "stub": stub_type(raw),
        "vietnam": vietnam_related(raw),
        "used": sorted(name for name, ids in used.items() if article_id in ids),
        "status": None,
    }
    if article_id in protected_ids:
        entry["status"] = "held_out"
        return entry, None
    text = clean_prose(raw) if len(raw) >= 1200 else None
    if text is None:
        entry["status"] = "filtered"
        return entry, None
    entry["chars"] = len(text)
    if article_keys(text, title) & protected_keys:
        entry["status"] = "near_held_out"
        return entry, None
    if entry["used"]:
        entry["status"] = "used"
        return entry, None
    entry["status"] = "candidate"
    return entry, {"id": article_id, "url": row["url"], "title": title, "text": text}


def shard_tasks(shards, limit=None):
    import pyarrow.parquet as pq

    tasks = [(str(path), group) for path in shards for group in range(pq.ParquetFile(path).num_row_groups)]
    return tasks[:limit] if limit else tasks


def read_group(task):
    import pyarrow.parquet as pq

    path, group = task
    for row in pq.ParquetFile(path).read_row_group(group, columns=list(FIELDS)).to_pylist():
        if all(isinstance(row.get(k), str) and row[k] for k in FIELDS):
            yield row


_STATE = {}


def _init(state):
    _STATE.update(state)


def _scan_group(task):
    return [
        describe(row, _STATE["used"], _STATE["protected_ids"], _STATE["protected_keys"]) for row in read_group(task)
    ]


def is_run_name(name):
    return all(w[:1].isupper() or w[:1].isdigit() for w in name.split())


def counted_text(text):
    """The lines of an article that can hold a mention: none of a stub, and no short heading lines."""
    if stub_type(text) not in (None, "city"):
        return ""
    return "\n".join(line for line in text.splitlines() if len(line) >= MIN_LINE)


def name_tables(candidates, dump_titles):
    """Run names and phrases to look for, each mapped to the candidate it counts for.

    A bracketed title counts under its bare name only if that name is two or
    more capitalised words that no other dump article has; a bare name shared
    by two candidates counts for neither.
    """
    bases = Counter(base_title(t) for t in dump_titles)
    owners, ambiguous = {}, set()
    for article_id, title in candidates:
        name = base_title(title)
        if name != title and (bases[name] > 1 or not is_run_name(name) or len(name.split()) < 2):
            ambiguous.add(article_id)
            continue
        if not name:
            ambiguous.add(article_id)
            continue
        if name in owners:
            ambiguous |= {article_id, owners[name]}
            continue
        owners[name] = article_id
    owners = {n: o for n, o in owners.items() if o not in ambiguous}
    runs, phrases = {}, {}
    for name, owner in owners.items():
        if is_run_name(name):
            runs[name] = owner
        elif len(name.split()) <= MAX_PHRASE_WORDS:
            phrases[name] = owner
            phrases[name[:1].lower() + name[1:]] = owner
    return runs, phrases, ambiguous


def mentions(text, runs, phrases, lengths):
    """Candidate ids whose title the text mentions."""
    found = {runs[r] for r in capitalized_runs(text) if r in runs}
    if lengths:
        found |= {phrases[p] for p in word_ngrams(text, lengths) if p in phrases}
    return found


def _count_group(task):
    counts = Counter()
    for row in read_group(task):
        found = mentions(counted_text(row["text"]), _STATE["runs"], _STATE["phrases"], _STATE["lengths"])
        found.discard(str(row["id"]))
        counts.update(found)
    return counts


def refuse_existing(*paths):
    for path in paths:
        if path.exists():
            sys.exit(f"Refusing to overwrite {path}")


def run_scan(args):
    refuse_existing(args.out)
    shards = sorted(args.shards.glob("*.parquet"))
    if not shards:
        sys.exit(f"No parquet shards in {args.shards}")
    used = {}
    for entry in args.used:
        name, _, path = entry.partition("=")
        used[name] = {str(r.get("article_id", r["id"])) for r in wiki_rows(path)}
    held_out = [Path(p) for p in args.held_out]
    protected_ids, protected_keys = protection(held_out)
    for path in args.held_out_ids:
        protected_ids |= {str(r["id"]) for r in read_jsonl(path)}
    args.out.mkdir(parents=True)
    counts, seen, seen_text = Counter(), set(), set()
    state = {"used": used, "protected_ids": protected_ids, "protected_keys": protected_keys}
    with (
        open(args.out / "inventory.jsonl", "x", encoding="utf-8", newline="\n") as inventory,
        open(args.out / "candidates.jsonl", "x", encoding="utf-8", newline="\n") as candidates,
        get_context("fork").Pool(args.workers, _init, (state,)) as pool,
    ):
        for results in pool.imap(_scan_group, shard_tasks(shards, args.groups)):
            for entry, candidate in results:
                if entry["id"] in seen:
                    counts["duplicate_id"] += 1
                    continue
                seen.add(entry["id"])
                if candidate is not None:
                    body = digest(normalized(candidate["text"]).encode())
                    if body in seen_text:
                        entry["status"], candidate = "duplicate_text", None
                    seen_text.add(body)
                counts[entry["status"]] += 1
                inventory.write(json.dumps(entry, ensure_ascii=False) + "\n")
                if candidate is not None:
                    candidates.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    summary = {
        "shards": {p.name: file_hash(p) for p in shards},
        "used": {e.partition("=")[0]: file_hash(e.partition("=")[2]) for e in args.used},
        "held_out": {str(p): file_hash(p) for p in held_out},
        "held_out_ids": {str(p): file_hash(p) for p in args.held_out_ids},
        "protected_ids": len(protected_ids),
        "protected_keys": len(protected_keys),
        "status": dict(counts),
        "outputs": {name: file_hash(args.out / name) for name in ("inventory.jsonl", "candidates.jsonl")},
    }
    with open(args.out / "summary.json", "x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def popularity_targets(inventory, ids=None):
    """(dump titles, (id, title) of the articles to count, ids missing from the inventory).

    Without ``ids`` the scan candidates are counted; with ``ids`` the listed
    articles are, whatever their scan status, so a training split that also
    holds earlier versions' articles can be ranked on one scale.
    """
    dump_titles, targets = [], []
    for row in inventory:
        dump_titles.append(row["title"])
        if (row["status"] == "candidate") if ids is None else (row["id"] in ids):
            targets.append((row["id"], row["title"]))
    missing = set() if ids is None else set(ids) - {article_id for article_id, _ in targets}
    return dump_titles, targets, missing


def run_popularity(args):
    refuse_existing(args.out)
    shards = sorted(args.shards.glob("*.parquet"))
    ids = None if args.ids is None else {str(row["id"]) for row in read_jsonl(args.ids)}
    dump_titles, candidates, missing = popularity_targets(read_jsonl(args.scan / "inventory.jsonl"), ids)
    if missing:
        sys.exit(f"{len(missing)} listed articles are not in the scan inventory")
    runs, phrases, ambiguous = name_tables(candidates, dump_titles)
    lengths = sorted({len(p.split()) for p in phrases})
    counts = Counter()
    state = {"runs": runs, "phrases": phrases, "lengths": lengths}
    with get_context("fork").Pool(args.workers, _init, (state,)) as pool:
        for partial in pool.imap_unordered(_count_group, shard_tasks(shards, args.groups)):
            counts.update(partial)
    with open(args.out, "x", encoding="utf-8", newline="\n") as stream:
        for article_id, title in candidates:
            stream.write(
                json.dumps(
                    {
                        "id": article_id,
                        "title": title,
                        "popularity": counts[article_id],
                        "ambiguous": article_id in ambiguous,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "candidates": len(candidates),
                "run_names": len(runs),
                "phrases": len(phrases),
                "ambiguous": len(ambiguous),
                "mentioned": sum(1 for c in counts.values() if c),
                "ids": None if args.ids is None else file_hash(args.ids),
                "sha256": file_hash(args.out),
            },
            indent=1,
        )
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan")
    scan.add_argument("--shards", type=Path, required=True)
    scan.add_argument("--used", action="append", default=[], metavar="NAME=PATH")
    scan.add_argument("--held-out", action="append", default=[], help="Held-out split file (JSONL with text)")
    scan.add_argument(
        "--held-out-ids", action="append", default=[], type=Path, help="JSONL whose rows' ids are held out (no text)"
    )
    scan.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    scan.add_argument("--groups", type=int, help="Read only the first N row groups (a smoke run)")
    scan.add_argument("--out", type=Path, required=True)
    popularity = commands.add_parser("popularity")
    popularity.add_argument("--shards", type=Path, required=True)
    popularity.add_argument("--scan", type=Path, required=True)
    popularity.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    popularity.add_argument("--groups", type=int, help="Read only the first N row groups (a smoke run)")
    popularity.add_argument("--ids", type=Path, help="JSONL whose rows' ids are counted instead of the scan candidates")
    popularity.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"scan": run_scan, "popularity": run_popularity}[args.command](args)


if __name__ == "__main__":
    main()

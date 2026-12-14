"""Build the v4 Wikipedia training set: the v3 training split plus ranked v4 candidates.

v4 keeps every v3 training article and adds candidates of the v4 scan
(``data.wiki_v4_scan``) in a fixed order:

1. articles whose opening mentions Việt Nam and that are not stubs come first:
   in the labelled sample about 1% of their text read as poor translation,
   against about 30% for the other articles, and no surface rule separated poor
   from good translation among those others well enough to filter them
   (``data.wiki_mt_check``);
2. then every other candidate by popularity, the number of other articles that
   mention its title, so the subjects other articles refer to come before
   obscure ones;
3. ties by a hash of the id.

Candidates join in that order until the training split reaches the target
token count. Stub articles (species, commune, region, asteroid, film and comune
templates) keep their place in the order but join only while all stub text,
v3 included, stays within the stub share of the projected training
characters; when the final split still ends above the share, the latest stubs
leave again.

Before an article is counted it loses every paragraph that holds a sentence of
the encyclopedic evaluation set (``data.eval_decontam``) and every paragraph of
160+ characters that a held-out file also contains. The rest of an article an
evaluation item was taken from stays, unless ``--drop-source-articles`` drops
it whole. Paragraphs found in more than 20 articles are removed as boilerplate,
and an article left below the v3 length rules is dropped.

New articles are grouped with every article they share a long paragraph, a
lead template or their whole text with. A group holding a v3 training article
stays in training; any other group goes to ``val_new`` or ``test_new`` by a hash
of its smallest id. The v3 validation and test splits are copied unchanged, and
the tokenizer is the frozen v3 one. Inputs are only read; the output directory
must not exist yet.

  python -m data.prepare_wiki_v4 --scan runs/wiki-v4/scan --popularity runs/wiki-v4/popularity.jsonl \\
      --v3-root . --eval configs/wiki-eval-v1 --held-out <held-out files> --out-root . --output outputs/v4-wiki
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys

from data.eval_decontam import Matcher, clean_article, load_eval
from data.prepare_expanded_dataset import digest, normalized, paragraph_hashes, paragraphs
from data.vi_tokenizer import encode_document, load_text_tokenizer
from data.wiki_inventory import STUB_ORDER
from data.wiki_v4_scan import file_hash, lead_key, read_jsonl, wiki_rows

SEED = "v4-wiki"
STUBS = tuple(name for name in STUB_ORDER if name != "city")
UBIQUITOUS = 20
MIN_CHARS, MIN_LONG_PARAGRAPHS, LONG_PARAGRAPH = 1200, 3, 100
FIELDS = ("id", "url", "title", "text")


def is_stub(stub):
    return stub in STUBS


def rank_key(row):
    first = row["vietnam"] and not is_stub(row["stub"])
    return (not first, -row["popularity"], digest(f"{SEED}-rank:{row['id']}".encode()))


def long_enough(text):
    return len(text) >= MIN_CHARS and sum(len(p) >= LONG_PARAGRAPH for p in paragraphs(text)) >= MIN_LONG_PARAGRAPHS


def drop_paragraphs(text, keys):
    """``text`` without the paragraphs whose long-paragraph hash is in ``keys``, and how many went."""
    parts = paragraphs(text)
    kept = [p for p in parts if not (len(p) >= 160 and digest(normalized(p).encode()) in keys)]
    return "\n\n".join(kept), len(parts) - len(kept)


_STATE = {}


def _init(state):
    _STATE.update(state)


def count_targets(text):
    return len(encode_document(_STATE["tokenizer"], text, _STATE["special"])) - 1


def prepare(row):
    """(row or None, record): one article after decontamination, with its target count."""
    text, held_out = drop_paragraphs(row["text"], _STATE["protected"])
    cleaned, decontam = clean_article(
        {**row, "text": text}, _STATE["matcher"], _STATE["sources"], _STATE["drop_sources"]
    )
    record = {
        "id": row["id"],
        "held_out_paragraphs": held_out,
        "eval_paragraphs": len(decontam.get("paragraphs", [])) if decontam else 0,
    }
    if cleaned is None:
        record["dropped"] = decontam["reason"]
    elif not long_enough(cleaned["text"]):
        record["dropped"] = "too_short"
    else:
        try:
            cleaned["targets"] = count_targets(cleaned["text"])
            return cleaned, record
        except ValueError:
            record["dropped"] = "tokenizer_round_trip"
    return None, record


def mapped(function, items, workers, state):
    """``function`` over ``items`` in order, in forked worker processes when ``workers`` > 1."""
    if workers <= 1:
        _init(state)
        yield from map(function, items)
        return
    with get_context("fork").Pool(workers, initializer=_init, initargs=(state,)) as pool:
        yield from pool.imap(function, items, chunksize=32)


def select(ranked, results, budget, stub_room, records):
    """Take ranked candidates, paired with their prepared rows, until ``budget`` targets."""
    chosen, counts, stub_chars, targets = [], Counter(), 0, 0
    for meta, (row, record) in zip(ranked, results):
        if targets >= budget:
            break
        counts["considered"] += 1
        if record["held_out_paragraphs"] or record["eval_paragraphs"] or "dropped" in record:
            records.append({**record, "part": "new"})
        if row is None:
            counts[f"dropped_{record['dropped']}"] += 1
            continue
        if is_stub(meta["stub"]):
            if stub_chars + len(row["text"]) > stub_room:
                counts["stub_over_share"] += 1
                continue
            stub_chars += len(row["text"])
        chosen.append((meta, row))
        targets += row["targets"]
    counts["chosen"] = len(chosen)
    return chosen, counts, targets


def remove_ubiquitous(rows):
    """Remove long paragraphs found in more than UBIQUITOUS articles; (paragraph kinds, articles changed)."""
    occurrences = Counter(key for row in rows for key in paragraph_hashes(row["text"]))
    ubiquitous = {key for key, count in occurrences.items() if count > UBIQUITOUS}
    changed = 0
    for row in rows:
        text, removed = drop_paragraphs(row["text"], ubiquitous)
        if removed:
            row["text"], changed = text, changed + 1
    return len(ubiquitous), changed


def group_split(rows, fixed, per_mille):
    """Split ``rows`` by connected groups; a group holding an id in ``fixed`` stays in train."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, row in enumerate(rows):
        keys = paragraph_hashes(row["text"]) | {"body:" + digest(normalized(row["text"]).encode())}
        lead = lead_key(row["text"], row["title"])
        if lead:
            keys.add(lead)
        for key in keys:
            if key in owners:
                a, b = find(i), find(owners[key])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    splits, sizes = {"train": [], "val_new": [], "test_new": []}, []
    for members in groups.values():
        if any(rows[i]["id"] in fixed for i in members):
            name = "train"
        else:
            key = min(str(rows[i]["id"]) for i in members)
            rank = int(digest(f"{SEED}-split:{key}".encode())[:12], 16) % 1000
            name = "test_new" if rank < per_mille else "val_new" if rank < 2 * per_mille else "train"
        splits[name].extend(rows[i] for i in members)
        sizes.append(len(members))
    duplicates, seen = 0, set()
    for name, part in splits.items():
        unique = []
        for row in sorted(part, key=lambda r: (r["id"] not in fixed, str(r["id"]))):
            body = digest(normalized(row["text"]).encode())
            if body in seen:
                duplicates += 1
            else:
                seen.add(body)
                unique.append(row)
        splits[name] = sorted(unique, key=lambda r: digest(f"{SEED}-order:{r['id']}".encode()))
    keys = {name: set().union(*(paragraph_hashes(r["text"]) for r in part)) for name, part in splits.items()}
    assert not keys["train"] & keys["val_new"] and not keys["train"] & keys["test_new"]
    assert not keys["val_new"] & keys["test_new"]
    return splits, {"groups": len(groups), "largest_group": max(sizes, default=0), "duplicate_texts": duplicates}


def trim_stubs(train, meta, share):
    """Drop the latest-ranked new stubs until stub text is within ``share`` of ``train``; ids dropped."""
    total = sum(len(r["text"]) for r in train)
    stub_total = sum(len(r["text"]) for r in train if is_stub(meta[r["id"]]["stub"]))
    new_stubs = sorted(
        (r for r in train if meta[r["id"]]["part"] == "new" and is_stub(meta[r["id"]]["stub"])),
        key=lambda r: meta[r["id"]]["rank"],
    )
    trimmed = set()
    while new_stubs and stub_total > share * total:
        row = new_stubs.pop()
        trimmed.add(row["id"])
        stub_total -= len(row["text"])
        total -= len(row["text"])
    return trimmed


def composition(rows, meta):
    table = defaultdict(lambda: {"articles": 0, "chars": 0})
    for row in rows:
        m = meta[row["id"]]
        for key in ("all", f"part={m['part']}", f"vietnam={int(m['vietnam'])}", f"stub={m['stub'] or 'none'}"):
            table[key]["articles"] += 1
            table[key]["chars"] += len(row["text"])
    total = table["all"]["chars"] or 1
    stub_chars = sum(v["chars"] for k, v in table.items() if k.startswith("stub=") and is_stub(k[5:]))
    return {"stub_share": round(stub_chars / total, 4), "cells": dict(sorted(table.items()))}


def short_name(path):
    return "/".join(Path(path).parts[-3:])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scan", type=Path, required=True, help="v4 scan directory: inventory.jsonl, candidates.jsonl")
    parser.add_argument("--popularity", type=Path, required=True)
    parser.add_argument("--v3-root", type=Path, required=True, help="directory holding outputs/v3-expanded")
    parser.add_argument("--v3-manifest", default="outputs/v3-expanded/manifest-256.json")
    parser.add_argument("--eval", type=Path, required=True, help="encyclopedic evaluation set (cloze, prompts)")
    parser.add_argument("--held-out", type=Path, nargs="+", required=True)
    parser.add_argument("--target-tokens", type=int, default=150_000_000)
    parser.add_argument("--stub-share", type=float, default=0.05)
    parser.add_argument(
        "--held-per-mille", type=int, default=10, help="share of new groups for each of val_new, test_new"
    )
    parser.add_argument(
        "--drop-source-articles",
        action="store_true",
        help="drop the articles evaluation items were taken from, not only their matching paragraphs",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory, relative to --out-root")
    args = parser.parse_args()
    output = args.out_root / args.output
    output.mkdir(parents=True, exist_ok=False)

    v3_manifest = json.loads((args.v3_root / args.v3_manifest).read_text(encoding="utf-8"))
    v3_files = v3_manifest["split"]["files"]
    for record in v3_files.values():
        assert file_hash(args.v3_root / record["file"]) == record["sha256"], record["file"]
    token_config = v3_manifest["tokenizer"]
    tokenizer = load_text_tokenizer(args.v3_root / token_config["file"], expected_sha256=token_config["sha256"])
    sentences, sources = load_eval(args.eval)
    protected = set()
    for path in args.held_out:
        for row in wiki_rows(path):
            if row.get("text"):
                protected |= paragraph_hashes(row["text"])
    state = {
        "protected": protected,
        "matcher": Matcher(sentences),
        "sources": set(sources),
        "drop_sources": args.drop_source_articles,
        "tokenizer": tokenizer,
        "special": token_config["special_token_ids"],
    }

    inventory = {r["id"]: r for r in read_jsonl(args.scan / "inventory.jsonl")}
    popularity = {r["id"]: r["popularity"] for r in read_jsonl(args.popularity)}
    v3_rows = [{k: r[k] for k in FIELDS} for r in read_jsonl(args.v3_root / v3_files["train"]["file"])]
    v3_ids = {r["id"] for r in v3_rows}
    meta, records, kept_v3 = {}, [], []
    for row, record in mapped(prepare, v3_rows, args.workers, state):
        if record["held_out_paragraphs"] or record["eval_paragraphs"] or "dropped" in record:
            records.append({**record, "part": "v3"})
        if row is not None:
            kept_v3.append(row)
            inv = inventory[row["id"]]
            meta[row["id"]] = {"part": "v3", "vietnam": inv["vietnam"], "stub": inv["stub"]}
    v3_chars = sum(len(r["text"]) for r in kept_v3)
    v3_targets = sum(r["targets"] for r in kept_v3)
    v3_stub_chars = sum(len(r["text"]) for r in kept_v3 if is_stub(meta[r["id"]]["stub"]))
    stub_room = args.stub_share * args.target_tokens * v3_chars / v3_targets - v3_stub_chars
    print(
        json.dumps({"v3_articles": len(kept_v3), "v3_targets": v3_targets, "stub_room": round(stub_room)}), flush=True
    )

    ranked = sorted(
        ({**inventory[i], "popularity": popularity[i]} for i in popularity if inventory[i]["status"] == "candidate"),
        key=rank_key,
    )
    texts = {r["id"]: {k: r[k] for k in FIELDS} for r in read_jsonl(args.scan / "candidates.jsonl")}
    assert not set(texts) & v3_ids and all(m["id"] in texts for m in ranked)
    with closing(mapped(prepare, (texts[m["id"]] for m in ranked), args.workers, state)) as results:
        chosen, counts, new_targets = select(ranked, results, args.target_tokens - v3_targets, stub_room, records)
    for position, (m, row) in enumerate(chosen, 1):
        meta[row["id"]] = {"part": "new", "vietnam": m["vietnam"], "stub": m["stub"], "rank": position}
    rows = kept_v3 + [row for _, row in chosen]
    ubiquitous, ubiquitous_changed = remove_ubiquitous(rows)
    short = sum(not long_enough(r["text"]) for r in rows)
    rows = [r for r in rows if long_enough(r["text"])]
    splits, grouping = group_split(rows, v3_ids, args.held_per_mille)
    trimmed = trim_stubs(splits["train"], meta, args.stub_share)
    splits["train"] = [r for r in splits["train"] if r["id"] not in trimmed]

    (output / "splits").mkdir()
    (output / "tokenizer").mkdir()
    tokenizer_path = args.output / "tokenizer/tokenizer.json"
    shutil.copyfile(args.v3_root / token_config["file"], args.out_root / tokenizer_path)
    files = {}
    for name in ("val", "test"):
        target = args.output / f"splits/{name}.jsonl"
        shutil.copyfile(args.v3_root / v3_files[name]["file"], args.out_root / target)
        assert file_hash(args.out_root / target) == v3_files[name]["sha256"]
        files[name] = {**v3_files[name], "file": target.as_posix(), "origin": v3_files[name]["file"]}
    for name in ("train", "val_new", "test_new"):
        target = args.output / f"splits/{name}.jsonl"
        raw = "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n" for r in splits[name]).encode()
        (args.out_root / target).write_bytes(raw)
        texts_only = [r["text"] for r in splits[name]]
        files[name] = {
            "file": target.as_posix(),
            "sha256": digest(raw),
            "articles": len(texts_only),
            "text_bytes_utf8": sum(len(t.encode()) for t in texts_only),
            "expected_targets_with_eos": sum(mapped(count_targets, texts_only, args.workers, state)),
        }
        print(name, json.dumps(files[name]), flush=True)

    in_split = {r["id"]: name for name, part in splits.items() for r in part}
    with open(output / "selection.jsonl", "x", encoding="utf-8", newline="\n") as out:
        for m, row in chosen:
            out.write(
                json.dumps(
                    {
                        "rank": meta[row["id"]]["rank"],
                        "id": row["id"],
                        "title": row["title"],
                        "popularity": m["popularity"],
                        "vietnam": m["vietnam"],
                        "stub": m["stub"],
                        "chars": len(row["text"]),
                        "split": in_split.get(row["id"], "dropped"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    last = chosen[-1][0] if chosen else None
    design = {
        "version": "v4-wiki",
        "seed": SEED,
        "base": {"manifest": args.v3_manifest, "sha256": file_hash(args.v3_root / args.v3_manifest)},
        "inputs": {
            "inventory": file_hash(args.scan / "inventory.jsonl"),
            "candidates": file_hash(args.scan / "candidates.jsonl"),
            "popularity": file_hash(args.popularity),
            "eval": {p.name: file_hash(p) for p in sorted(args.eval.glob("*.jsonl"))},
            "held_out": {short_name(p): file_hash(p) for p in args.held_out},
        },
        "order": "non-stub articles with a Việt Nam opening first, then popularity (descending), then SHA256 of the id",
        "target_tokens": args.target_tokens,
        "stub_types": list(STUBS),
        "stub_share_max": args.stub_share,
        "held_per_mille": args.held_per_mille,
        "ubiquitous_over": UBIQUITOUS,
        "length_rules": {
            "min_chars": MIN_CHARS,
            "min_long_paragraphs": MIN_LONG_PARAGRAPHS,
            "long_paragraph_chars": LONG_PARAGRAPH,
        },
        "decontamination": "paragraphs holding an evaluation sentence removed; long paragraphs shared with a "
        "held-out file removed",
        "drop_source_articles": args.drop_source_articles,
        "test_policy": "Do not evaluate test or test_new before model and configuration selection is locked",
    }
    audit = {
        "v3": {
            "articles_in": len(v3_rows),
            "articles_kept": len(kept_v3),
            "targets_before_split": v3_targets,
            "stub_chars": v3_stub_chars,
        },
        "selection": {
            **counts,
            "candidates": len(ranked),
            "targets_before_split": new_targets,
            "stub_room_chars": round(stub_room),
            "last_chosen": {k: last[k] for k in ("id", "title", "popularity", "vietnam")} if last else None,
        },
        "cleaning": {
            "held_out_paragraphs_removed": sum(r["held_out_paragraphs"] for r in records),
            "eval_paragraphs_removed": sum(r["eval_paragraphs"] for r in records),
            "dropped": dict(Counter(f"{r['part']}:{r['dropped']}" for r in records if "dropped" in r)),
            "ubiquitous_paragraphs": ubiquitous,
            "articles_changed_by_ubiquitous": ubiquitous_changed,
            "dropped_short_after_ubiquitous": short,
            "stubs_trimmed_after_split": len(trimmed),
        },
        "grouping": grouping,
        "composition": {name: composition(splits[name], meta) for name in ("train", "val_new", "test_new")},
        "records": records,
    }
    (output / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    order = ("train", "val", "val_new", "test", "test_new")
    for context in (128, 256):
        manifest = {
            "version": f"v4-wiki-c{context}",
            "source": v3_manifest["source"],
            "selection": design,
            "split": {
                "seed": SEED,
                "files": {name: files[name] for name in order},
                "audit": "audit.json",
                "selection": "selection.jsonl",
            },
            "tokenizer": {**token_config, "file": tokenizer_path.as_posix()},
            "batch_contract": {"context_length": context, "target_ignore_index": -100, "padding_side": "right"},
        }
        (output / f"manifest-{context}.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    summary = {
        "files": {n: {k: files[n].get(k) for k in ("articles", "expected_targets_with_eos")} for n in order},
        "stub_share_train": audit["composition"]["train"]["stub_share"],
        "selection": audit["selection"],
        "cleaning": audit["cleaning"],
        "grouping": grouping,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("DATASET_READY", flush=True)


if __name__ == "__main__":
    main()

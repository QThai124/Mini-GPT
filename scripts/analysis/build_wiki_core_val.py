"""Build a held-out set of popular Wikipedia lead sections in six topic groups, for per-group NLL.

Articles come from the offline reference index, which already leaves out the v3
validation and test articles. In each group the articles mentioned by the most
other articles are taken first, round-robin over kinds, skipping every article
of a listed training file and every subject and source article of the
encyclopedic evaluation set. Groups and popularity are those of
``scripts.analysis.build_wiki_eval``.

The text is the lead passages stored in the index, joined by blank lines as in
the training splits; it is not the whole article. Two manifests, context 128 and
256, select the same files. A later training mix must leave these articles out.
"""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from data.vi_tokenizer import SPECIAL_TOKENS, encode_document, load_text_tokenizer
from scripts.analysis.build_wiki_eval import (
    DATABASE,
    ROOT,
    VIETNAM,
    diverse,
    h,
    read_database,
    sha256,
    shown,
    without_parentheses,
)

GROUP_ORDER = ("person", "city", "country", "science", "history", "culture")
TOKENIZER_MANIFEST = ROOT / "outputs/v3-expanded/manifest-256.json"
EVAL = ROOT / "configs/wiki-eval-v1"
CONTEXTS = (128, 256)


def used_articles(path):
    """Wikipedia article IDs in a training file; rows of another source are skipped."""
    found = set()
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source", "wikimedia/wikipedia") != "wikimedia/wikipedia":
                continue
            found.add(str(row.get("article_id", row["id"])))
    return found


def evaluation_subjects(directory):
    """Titles and article IDs of every subject and source article in the evaluation set."""
    titles, ids = set(), set()
    for name in ("cloze.jsonl", "prompts.jsonl"):
        with open(Path(directory) / name, encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                titles.add(row["source"]["title"])
                ids.add(str(row["source"]["article_id"]))
                if "subject" in row:
                    titles.add(row["subject"])
    return titles, ids


def select(groups, popularity, *, per_group, skip_ids, skip_titles, drop):
    """The most mentioned articles of each group, round-robin over kinds; dropped titles are passed over."""
    chosen, taken = {}, set()
    for group in GROUP_ORDER:
        ranked = sorted(
            (
                g
                for g in groups[group]
                if str(g["article_id"]) not in skip_ids
                and g["title"] not in skip_titles
                and g["title"] not in drop
                and str(g["article_id"]) not in taken
            ),
            key=lambda g: (-popularity.get(g["title"], 0), h(g["title"])),
        )
        chosen[group] = diverse(ranked, per_group)
        taken |= {str(g["article_id"]) for g in chosen[group]}
    return chosen


def lead_texts(db, article_ids):
    """Stored passages of each article in index order, joined by blank lines (one scan of the FTS table)."""
    wanted = {str(i): [] for i in article_ids}
    for article_id, body in db.execute("SELECT article_id, body FROM passages ORDER BY rowid"):
        if str(article_id) in wanted and body.strip():
            wanted[str(article_id)].append(body.strip())
    return {article_id: "\n\n".join(bodies) for article_id, bodies in wanted.items()}


def write_jsonl(path, rows):
    with open(path, "x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def manifest_for(files, tokenizer_block, context_length):
    return {
        "version": "wiki-core-val-v1",
        "scope": __doc__.split("\n\n")[0],
        "split": {"files": files},
        "tokenizer": tokenizer_block,
        "batch_contract": {"context_length": context_length, "target_ignore_index": -100, "padding_side": "right"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--eval", type=Path, default=EVAL)
    parser.add_argument(
        "--used",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="training file whose Wikipedia articles are left out; repeat per file",
    )
    parser.add_argument("--review", type=Path, help='{"drop": {title: reason}}: articles read as the wrong group')
    parser.add_argument("--per-group", type=int, default=50)
    parser.add_argument(
        "--out", type=Path, required=True, help="directory inside the source root, new or holding only review.json"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT):
        raise SystemExit("The output must be inside the source root, where manifests resolve their files")
    if out.exists() and any(p.name != "review.json" for p in out.iterdir()):
        raise SystemExit(f"Refusing to write into {out}: it holds more than a review file")
    out.mkdir(parents=True, exist_ok=True)
    used = {}
    for spec in args.used:
        name, _, path = spec.partition("=")
        used[name] = (Path(path), used_articles(path))
    skip_ids = set().union(*(ids for _, ids in used.values()))
    eval_titles, eval_ids = evaluation_subjects(args.eval)
    drop = json.loads(args.review.read_text(encoding="utf-8")).get("drop", {}) if args.review else {}

    _, groups, popularity, _ = read_database(args.database)
    chosen = select(
        groups, popularity, per_group=args.per_group, skip_ids=skip_ids | eval_ids, skip_titles=eval_titles, drop=drop
    )

    tokenizer_block = json.loads(TOKENIZER_MANIFEST.read_text(encoding="utf-8"))["tokenizer"]
    tokenizer = load_text_tokenizer(ROOT / tokenizer_block["file"], expected_sha256=tokenizer_block["sha256"])
    special = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    files, selection = {}, []
    with closing(sqlite3.connect(f"{Path(args.database).resolve().as_uri()}?mode=ro", uri=True)) as db:
        texts = lead_texts(db, (g["article_id"] for group in GROUP_ORDER for g in chosen[group]))
    for group in GROUP_ORDER:
        rows, targets = [], 0
        for g in chosen[group]:
            text = texts[str(g["article_id"])]
            rows.append({"id": str(g["article_id"]), "title": g["title"], "url": g["url"], "text": text})
            targets += len(encode_document(tokenizer, text, special)) - 1
            selection.append(
                {
                    "group": group,
                    "kind": g["kind"],
                    "id": str(g["article_id"]),
                    "title": g["title"],
                    "popularity": popularity.get(g["title"], 0),
                    "characters": len(text),
                    "vietnam_related": bool(VIETNAM.search(without_parentheses(g["sentence"]))),
                    "sentence": g["sentence"],
                }
            )
        path = out / f"core_{group}.jsonl"
        write_jsonl(path, rows)
        files[f"core_{group}"] = {
            "file": shown(path),
            "sha256": sha256(path),
            "articles": len(rows),
            "expected_targets_with_eos": targets,
        }
    write_jsonl(out / "selection.jsonl", selection)
    for context in CONTEXTS:
        with open(out / f"manifest-{context}.json", "x", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest_for(files, tokenizer_block, context), stream, ensure_ascii=False, indent=1)
            stream.write("\n")
    summary = {
        "per_group": args.per_group,
        "articles": {group: len(chosen[group]) for group in GROUP_ORDER},
        "kinds": {group: Counter(g["kind"] for g in chosen[group]) for group in GROUP_ORDER},
        "vietnam_related": Counter(s["group"] for s in selection if s["vietnam_related"]),
        "targets_with_eos": {name: record["expected_targets_with_eos"] for name, record in files.items()},
        "left_out": {
            "training_articles": {name: len(ids) for name, (_, ids) in used.items()},
            "evaluation_titles": len(eval_titles),
            "evaluation_articles": len(eval_ids),
            "dropped_on_review": len(drop),
            "dropped_matching_no_candidate": sorted(set(drop) - {g["title"] for v in groups.values() for g in v}),
        },
        "inputs_sha256": {
            shown(p): sha256(p)
            for p in (
                args.database,
                Path(__file__),
                TOKENIZER_MANIFEST,
                args.eval / "cloze.jsonl",
                args.eval / "prompts.jsonl",
                *(path for path, _ in used.values()),
                *([args.review] if args.review else []),
            )
        },
        "outputs_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "review.json"},
    }
    with open(out / "summary.json", "x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({k: summary[k] for k in ("articles", "vietnam_related", "targets_with_eos")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

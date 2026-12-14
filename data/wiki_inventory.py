"""Inventory of Wikipedia articles for planning a training mix.

For each article: its length, the stub type its first sentence names (the types
the encyclopedic evaluation counts as off-template: species, commune, region,
city, comune, asteroid, film), whether its opening mentions Việt Nam, and which
earlier training splits already hold it. The summary gives article and
character totals per stub type and for the articles no split holds yet, so a
mix can cap stub text and see what is left to add.

Input is a JSONL file of articles (id, title, text) or the reference database
built for offline search, opened read-only. Both outputs are new files.

  python -m data.wiki_inventory --database artifacts/knowledge/wiki-reference-v3-alias/knowledge.sqlite \
      --used v3-train=outputs/v3-expanded/splits/train.jsonl --articles inventory.jsonl --summary summary.json
"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

from data.wiki_domestic_prose import DOMESTIC_INTRO
from evaluate.wiki_eval import STUB_TYPES

# Types that describe a stub only when they open the article; "city" is kept
# apart because a real city article opens the same way.
STUB_ORDER = ("species", "commune", "region", "asteroid", "film", "comune", "city")
LENGTH_BUCKETS = (500, 1000, 2000, 5000, 20000)


def first_sentence(text):
    text = unicodedata.normalize("NFC", text.strip())
    return re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]


def stub_type(text):
    """The first stub type named in the first sentence, in STUB_ORDER, or None."""
    sentence = first_sentence(text)
    return next((name for name in STUB_ORDER if STUB_TYPES[name].search(sentence)), None)


def vietnam_related(text):
    return bool(DOMESTIC_INTRO.search(unicodedata.normalize("NFC", text[:1500])))


def length_bucket(chars):
    return next((f"<{limit}" for limit in LENGTH_BUCKETS if chars < limit), f">={LENGTH_BUCKETS[-1]}")


def describe(article, used):
    text = article["text"]
    return {
        "id": str(article["id"]),
        "title": article.get("title"),
        "chars": len(text),
        "stub": stub_type(text),
        "vietnam": vietnam_related(text),
        "used": sorted(name for name, ids in used.items() if str(article["id"]) in ids),
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_database(path):
    """Articles of the offline reference database, passages joined in stored order."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute("SELECT c0, c1, c3 FROM passages_content ORDER BY c0, id")
        current, title, parts = None, None, []
        for article_id, article_title, body in rows:
            if article_id != current:
                if current is not None:
                    yield {"id": current, "title": title, "text": "\n".join(parts)}
                current, title, parts = article_id, article_title, []
            parts.append(body)
        if current is not None:
            yield {"id": current, "title": title, "text": "\n".join(parts)}


def read_ids(path):
    return {str(row["id"]) for row in read_jsonl(path)}


def summarize(rows):
    def block(selected):
        return {"articles": len(selected), "chars": sum(r["chars"] for r in selected)}

    total = block(rows)
    unused = [r for r in rows if not r["used"]]
    by_stub = Counter(r["stub"] for r in rows)
    summary = {
        "all": total,
        "stub_types": {
            str(name): {
                **block([r for r in rows if r["stub"] == name]),
                "unused": block([r for r in unused if r["stub"] == name]),
            }
            for name, _ in by_stub.most_common()
        },
        "vietnam_related": {
            **block([r for r in rows if r["vietnam"]]),
            "unused": block([r for r in unused if r["vietnam"]]),
        },
        "unused": block(unused),
        "unused_without_stub": block([r for r in unused if r["stub"] in (None, "city")]),
        "length_buckets": {
            name: block([r for r in rows if length_bucket(r["chars"]) == name])
            for name in [f"<{x}" for x in LENGTH_BUCKETS] + [f">={LENGTH_BUCKETS[-1]}"]
        },
    }
    used_names = sorted({name for r in rows for name in r["used"]})
    summary["used"] = {name: block([r for r in rows if name in r["used"]]) for name in used_names}
    stub_chars = sum(r["chars"] for r in rows if r["stub"] not in (None, "city"))
    summary["stub_char_share"] = stub_chars / total["chars"] if total["chars"] else 0.0
    return summary


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jsonl", type=Path, help="Articles with id, title, text")
    source.add_argument("--database", type=Path, help="Reference database for offline search")
    parser.add_argument(
        "--used",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="A training split (JSONL with id) that already holds articles; repeatable",
    )
    parser.add_argument("--articles", type=Path, required=True, help="New JSONL, one row per article")
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.articles, args.summary):
        if path.exists():
            parser.error(f"Refusing to overwrite {path}")
    used, used_hashes = {}, {}
    for entry in args.used:
        name, _, path = entry.partition("=")
        if not name or not path:
            parser.error("--used takes NAME=PATH")
        used[name], used_hashes[name] = read_ids(path), file_hash(path)
    articles = read_jsonl(args.jsonl) if args.jsonl else read_database(args.database)
    rows = []
    with open(args.articles, "x", encoding="utf-8", newline="\n") as out:
        for article in articles:
            row = describe(article, used)
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    input_path = args.jsonl or args.database
    summary = {
        "input": input_path.name,
        "input_sha256": file_hash(input_path),
        "used_sha256": used_hashes,
        "articles_sha256": file_hash(args.articles),
        **summarize(rows),
    }
    with open(args.summary, "x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

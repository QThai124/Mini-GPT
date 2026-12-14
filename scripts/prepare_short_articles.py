"""Opening of the articles a reference index leaves out, for scripts/build_name_store.py.

    python -m scripts.prepare_short_articles --shards SHARDS --index INDEX --output DIR [--workers 8]

The index holds articles with several opening paragraphs; most articles of Wikipedia are shorter ("Lavrinhas là
một đô thị thuộc bang São Paulo, Brasil."). For every article of the shards that the index does not hold, the
opening prose (``lead``: at most three paragraphs of whole sentences, cut to 600 characters at a sentence end)
is kept when
  - the article is not a disambiguation page (by its title or its opening),
  - the opening has at least 40 characters, and
  - its first sentence starts with the title's first word and holds "là": it says what the subject is.
Writes DIR/articles.jsonl (id, title, url, text = the opening) in the order of the shards and DIR/source.json
with the counts. Needs pyarrow.
"""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import closing
from multiprocessing import Pool
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote

from data.clean_vi_wikipedia import RESIDUAL_WIKI, clean_text
from data.prepare_expanded_dataset import END_SECTIONS, normalized, paragraphs

SENTENCE = re.compile(r"(?<=[.!?…])\s+")
WHOLE = re.compile(r"[.!?…][\"'”’»)\]]*$")
COPULA = re.compile(r"(?<!\w)là(?!\w)")
LISTS = (
    "có thể là",
    "có thể chỉ",
    "có thể đề cập",
    "có thể muốn nói",
    "có thể có nghĩa",
    "có thể nói đến",
    "có thể dùng để chỉ",
    "định hướng",
    "có thể hiểu là",
    "có thể được hiểu",
)


def lead(raw):
    """Opening prose of an article: at most three whole-sentence paragraphs, cut to 600 characters."""
    cleaned, _ = clean_text(raw)
    kept = []
    for paragraph in paragraphs(cleaned):
        if normalized(paragraph).strip(" =:") in END_SECTIONS:
            break
        if RESIDUAL_WIKI.search(paragraph) or paragraph.startswith(("|", "*", "#", "!")):
            continue
        if len(paragraph) < 25 or sum(c.isalpha() for c in paragraph) / len(paragraph) < 0.6:
            continue
        if not WHOLE.search(paragraph):
            continue  # a heading or an entry of a list
        kept.append(paragraph)
        if len(kept) >= 3:
            break
    chosen = []
    for sentence in SENTENCE.split(" ".join(kept)):
        if chosen and len(" ".join(chosen + [sentence])) > 600:
            break
        chosen.append(sentence)
    return " ".join(chosen)


def judge(row):
    """(what happens to the article, its row for articles.jsonl or None) for (id, title, url, text)."""
    ident, title, url, raw = row
    if "(định hướng)" in title:
        return "disambiguation", None
    text = lead(raw)
    first = SENTENCE.split(text)[0] if text else ""
    if any(mark in text[:300].lower() for mark in LISTS):
        return "disambiguation", None
    if len(text) < 40:
        return "no whole-sentence opening", None
    words = title.split()
    if not words or not COPULA.search(first) or not first.lower().startswith(words[0].lower()):
        return "no definition", None
    band = "under 500" if len(raw) < 500 else "500-2000" if len(raw) < 2000 else "2000 and more"
    return "kept, " + band, {"id": ident, "title": title, "url": url, "text": text}


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True, help="reference index whose articles are left out")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    uri = "file:" + quote((args.index / "knowledge.sqlite").resolve().as_posix(), safe="/:") + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        held = {str(row[0]) for row in connection.execute("SELECT article_id FROM articles")}
    counts, scanned = Counter(), 0
    filename = args.output / "articles.jsonl"
    with Pool(args.workers) as pool, filename.open("w", encoding="utf-8", newline="\n") as stream:
        for shard in sorted(args.shards.glob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8192, columns=["id", "title", "url", "text"]):
                rows = [(r["id"], r["title"], r["url"], r["text"]) for r in batch.to_pylist()]
                scanned += len(rows)
                rows = [r for r in rows if r[0] not in held]
                for kind, row in pool.imap(judge, rows, chunksize=256):
                    counts[kind] += 1
                    if row is not None:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(shard.name, scanned, dict(counts), flush=True)
    with filename.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = {
        "purpose": "reference_retrieval_only_not_model_training_or_evaluation",
        "source": json.loads((args.shards / "source.json").read_text(encoding="utf-8")),
        "index_sha256": json.loads((args.index / "index.json").read_text(encoding="utf-8"))["database_sha256"],
        "scanned": scanned,
        "in_index": len(held),
        "outside_index": sum(counts.values()),
        "counts": dict(sorted(counts.items())),
        "kept": sum(v for k, v in counts.items() if k.startswith("kept")),
        "sha256": digest,
    }
    (args.output / "source.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

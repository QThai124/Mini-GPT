"""Add Wikipedia's redirects and the short articles a reference index leaves out (names.sqlite).

    python -m scripts.build_name_store --index INDEX --redirects redirects.tsv --short articles.jsonl

``inference.retrieval.NameStore`` reads the store. --redirects is the table scripts/prepare_redirects.py writes
(source title, target page id, target title, section); --short holds the articles
scripts/prepare_short_articles.py keeps (id, title, url, text). The store also counts, for each word, the
index's titles written like proper names that open with it (``title_openers``), so it belongs to this index
alone. index.json then names the store, its checksum and its sources.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from urllib.parse import quote, urlparse

from train.common import file_hash, write_json
from inference.retrieval import DISAMBIGUATION, name_keys, title_openers

STORE = "names.sqlite"


def redirect_rows(path):
    with Path(path).open(encoding="utf-8", newline="\n") as stream:
        for line in stream:
            source, target, _, section = line.rstrip("\n").split("\t")
            typed, folded = name_keys(source)
            yield source, typed, folded, source.isupper(), target, bool(section)


def short_rows(path, held):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            article_id, title = str(row["id"]), row["title"]
            url = urlparse(row["url"])
            if url.scheme != "https" or url.hostname != "vi.wikipedia.org":
                raise ValueError("Unexpected source URL")
            if article_id in held:
                raise ValueError(f"The index already holds article {article_id}")
            yield article_id, title, row["url"], row["text"], name_keys(title)[0], title.isupper()


def build(index, redirects, short):
    index = Path(index)
    meta = json.loads((index / "index.json").read_text(encoding="utf-8"))
    database = index / STORE
    if "names" in meta or database.exists():
        raise ValueError("The index already has a name store")
    uri = "file:" + quote((index / "knowledge.sqlite").resolve().as_posix(), safe="/:") + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        held = dict(
            connection.execute(
                "SELECT a.article_id,p.title FROM articles a JOIN passages p " "ON p.rowid=a.first_passage"
            )
        )
    openers = title_openers(title for title in held.values() if not title.endswith(DISAMBIGUATION))
    try:
        with closing(sqlite3.connect(database)) as connection:
            connection.execute(
                "CREATE TABLE redirects (source TEXT PRIMARY KEY, written TEXT, folded TEXT, "
                "capitals INTEGER, target TEXT, section INTEGER) WITHOUT ROWID"
            )
            connection.execute(
                "CREATE TABLE short (article_id TEXT PRIMARY KEY, title TEXT, url TEXT, body TEXT, "
                "written TEXT, capitals INTEGER)"
            )
            connection.execute("CREATE TABLE openers (written TEXT PRIMARY KEY, titles INTEGER) WITHOUT ROWID")
            connection.executemany("INSERT INTO redirects VALUES(?,?,?,?,?,?)", redirect_rows(redirects))
            connection.executemany("INSERT INTO short VALUES(?,?,?,?,?,?)", short_rows(short, held))
            connection.executemany("INSERT INTO openers VALUES(?,?)", sorted(openers.items()))
            connection.execute("CREATE INDEX redirect_written ON redirects(written, capitals)")
            connection.execute("CREATE INDEX redirect_folded ON redirects(folded, capitals)")
            connection.execute("CREATE INDEX short_written ON short(written, capitals)")
            counts = {
                table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("redirects", "short", "openers")
            }
            connection.commit()
    except BaseException:
        database.unlink(missing_ok=True)
        raise
    meta["names"] = {
        "file": STORE,
        "sha256": file_hash(database),
        "redirects": counts["redirects"],
        "short_articles": counts["short"],
        "title_openers": counts["openers"],
        "sources": [{"file": Path(path).name, "sha256": file_hash(path)} for path in (redirects, short)],
    }
    write_json(index / "index.json", meta)
    return meta["names"]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True, help="reference index folder to add the store to")
    parser.add_argument("--redirects", type=Path, required=True)
    parser.add_argument("--short", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.index, args.redirects, args.short), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

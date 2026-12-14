"""Create a versioned, checksummed SQLite FTS5 corpus for quoted retrieval."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from urllib.parse import urlparse

from train.common import write_json
from inference.retrieval import normalize, introduction_aliases


def chunks(text, limit=1400):
    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if len(paragraph) < 80:
            continue
        start = 0
        while start < len(paragraph):
            end = min(start + limit, len(paragraph))
            if end < len(paragraph):
                boundary = paragraph.rfind(" ", start + limit // 2, end)
                if boundary > start:
                    end = boundary
            yield paragraph[start:end]
            start = end
            while start < len(paragraph) and paragraph[start].isspace():
                start += 1


def build(corpora, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    database = output / "knowledge.sqlite"
    sources = []
    ids = set()
    count = 0
    with closing(sqlite3.connect(database)) as connection:
        connection.execute(
            "CREATE VIRTUAL TABLE passages USING fts5(article_id UNINDEXED,title UNINDEXED,url UNINDEXED,body UNINDEXED,title_terms,body_terms,tokenize='unicode61 remove_diacritics 2')"
        )
        connection.execute(
            'CREATE TABLE articles (article_id TEXT PRIMARY KEY, title_norm TEXT, first_passage INTEGER)'
        )
        connection.execute('CREATE INDEX article_title ON articles(title_norm)')
        connection.execute('CREATE TABLE aliases (alias_norm TEXT, article_id TEXT)')
        connection.execute('CREATE INDEX alias_name ON aliases(alias_norm)')
        for filename in corpora:
            path = Path(filename)
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            sources.append({"file": path.name, "sha256": digest})
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['id'] in ids:
                        continue
                    url = urlparse(row['url'])
                    if url.scheme != 'https' or url.hostname != 'vi.wikipedia.org':
                        raise ValueError('Unexpected source URL')
                    ids.add(row['id'])
                    records = [
                        (row['id'], row['title'], row['url'], p, normalize(row['title']), normalize(p))
                        for p in chunks(row['text'])
                    ]
                    if records:
                        connection.execute(
                            'INSERT INTO articles VALUES(?,?,?)', (str(row['id']), normalize(row['title']), count + 1)
                        )
                        connection.executemany(
                            'INSERT INTO aliases VALUES(?,?)',
                            [(alias, str(row['id'])) for alias in introduction_aliases(records[0][3])],
                        )
                    connection.executemany('INSERT INTO passages VALUES(?,?,?,?,?,?)', records)
                    count += len(records)
        connection.execute("INSERT INTO passages(passages) VALUES('optimize')")
        connection.commit()
    with database.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    meta = {
        "format": "mini-gpt-reference-v3",
        "corpus_date": "2023-11-01",
        "database_sha256": digest,
        "articles": len(ids),
        "passages": count,
        "sources": sources,
        "attribution": "Người đóng góp Wikipedia tiếng Việt; URL từng bài trong kết quả.",
        "license_tags": ["cc-by-sa-3.0", "gfdl"],
        "behavior": "Return exact corpus excerpts with URLs; do not synthesize factual answers.",
    }
    write_json(output / 'index.json', meta)
    return meta


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, default=Path('artifacts/knowledge/wiki-reference-v3-alias'))
    a = p.parse_args()
    print(json.dumps(build(a.corpus, a.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Wikipedia's redirects as a table for scripts/build_name_store.py. Standard library only.

    python -I scripts/prepare_redirects.py --page viwiki-DATE-page.sql.gz --redirect viwiki-DATE-redirect.sql.gz
                                           --output DIR

A redirect is a page that sends one name to an article ("Bác Hồ" to Hồ Chí Minh). The two files are the page
and redirect tables of a Wikipedia SQL dump. They are read as text, line by line: nothing in them is executed.
From the page table the rows of namespace 0 are kept (page id, title, whether the page is a redirect); from
the redirect table the rows whose target is in namespace 0 of the same wiki. Writes
  DIR/redirects.tsv   source title, target page id, target title, section ("" when the redirect leads to the
                      whole article): one line per redirect from a page of namespace 0 to an existing page
                      of namespace 0 that is not itself a redirect; titles with spaces, not underscores
  DIR/summary.json    the two files' checksums and the counts of what was read, kept and left out
The reference index names its articles by the same page ids. Refuses to write into a folder that exists.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

STRING = r"'((?:[^'\\]|\\.)*)'"
PAGE = re.compile(r"\((\d+),(-?\d+)," + STRING + r",(\d),")
OPTIONAL = "(?:" + STRING + "|NULL)"
REDIRECT = re.compile(r"\((\d+),(-?\d+)," + STRING + "," + OPTIONAL + "," + OPTIONAL + r"\)")
ESCAPE = re.compile(r"\\(.)")
PLAIN = {"0": "\0", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a", "b": "\b"}


def text(value):
    return ESCAPE.sub(lambda m: PLAIN.get(m.group(1), m.group(1)), value).replace("_", " ")


def rows(path, table, pattern):
    """Tuples of the table's INSERT statements, whether a statement stands on one line or one tuple per line."""
    start, inside = f"INSERT INTO `{table}` VALUES", False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="\n") as stream:
        for line in stream:
            if line.startswith(start):
                inside = True
                yield from pattern.finditer(line, len(start))
            elif inside and line.startswith("("):
                yield from pattern.finditer(line)
            else:
                inside = False


def redirects(page_path, redirect_path):
    """(rows of the table, counts): each row is (source title, target page id, target title, section)."""
    counts = {"page_rows": 0, "pages_of_namespace_0": 0, "redirect_pages_of_namespace_0": 0, "redirect_rows": 0}
    titles, is_redirect = {}, set()
    for match in rows(page_path, "page", PAGE):
        counts["page_rows"] += 1
        if match.group(2) == "0":
            page_id = int(match.group(1))
            titles[page_id] = text(match.group(3))
            if match.group(4) == "1":
                is_redirect.add(page_id)
    counts["pages_of_namespace_0"] = len(titles)
    counts["redirect_pages_of_namespace_0"] = len(is_redirect)
    by_title = {title: page_id for page_id, title in titles.items() if page_id not in is_redirect}
    redirect_titles = {titles[page_id] for page_id in is_redirect}
    left = {
        "source not a page of namespace 0": 0,
        "target in another namespace": 0,
        "interwiki target": 0,
        "target page missing": 0,
        "target is a redirect": 0,
        "title with a tab or a line break": 0,
    }
    kept = []
    for match in rows(redirect_path, "redirect", REDIRECT):
        counts["redirect_rows"] += 1
        source, namespace = int(match.group(1)), match.group(2)
        target, interwiki, section = text(match.group(3)), match.group(4) or "", text(match.group(5) or "")
        if source not in titles:
            left["source not a page of namespace 0"] += 1
        elif namespace != "0":
            left["target in another namespace"] += 1
        elif interwiki:
            left["interwiki target"] += 1
        elif target not in by_title:
            left["target is a redirect" if target in redirect_titles else "target page missing"] += 1
        elif any(c in value for value in (titles[source], target, section) for c in "\t\n\r"):
            left["title with a tab or a line break"] += 1
        else:
            kept.append((titles[source], by_title[target], target, section))
    counts["kept"] = len(kept)
    counts["left_out"] = left
    counts["kept_with_a_section"] = sum(bool(row[3]) for row in kept)
    counts["distinct_targets"] = len({row[1] for row in kept})
    return sorted(kept), counts


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", type=Path, required=True)
    parser.add_argument("--redirect", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    kept, counts = redirects(args.page, args.redirect)
    args.output.mkdir(parents=True)
    with (args.output / "redirects.tsv").open("w", encoding="utf-8", newline="\n") as stream:
        for source, target_id, target, section in kept:
            stream.write(f"{source}\t{target_id}\t{target}\t{section}\n")
    summary = {
        "sources": [{"file": path.name, "sha256": checksum(path)} for path in (args.page, args.redirect)],
        **counts,
        "sha256": checksum(args.output / "redirects.tsv"),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

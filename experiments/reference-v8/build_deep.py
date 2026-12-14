"""Deep store for a trial index: sentences of the whole article, page lengths and the things a shared name means.

    build_deep.py --rows viwiki-rows.jsonl.gz --index INDEX --output deep.sqlite [--workers 16] [--limit N]

Reads the export's rows (id, title, text) and the reference index (knowledge.sqlite, names.sqlite); writes one
new file and nothing else. Tables:

  deep(article_id, place, kind, sentence)
      For every article the index holds: the sentences of its prose, in order, that open with the article's
      own name and are not in the paragraphs the index stores. kind "name": the sentence opens with the title,
      the title without its parenthesis, or another name the opening gives. kind "short": it opens with the
      last word of a title written like a person's name ("Einstein sinh ra …" in «Albert Einstein»), followed
      by a word typed small. A sentence must pass the tests a stored sentence passes (closed, no bracket left,
      at most MAX_SENTENCE_WORDS words, not cut at an initial, not half in English).
  lengths(article_id, characters)
      Characters of the raw text of every page of the export: how much is written about it.
  senses(written, rank, article_id, title, characters, how)
      For a name that several pages share: the pages it may mean, longest text first (at most KEEP). A page
      counts when the index or its store of short articles holds it and (how) "base": its title without the
      parenthesis is the name; "place": its title is the name, a comma and more ("Xuân Sơn, Sơn Tây"); or
      "listed": a line of the name's disambiguation page begins with its title or with a redirect to it, and
      that title or redirect is the name with more after it, or the name after a word for a kind of place.

Run from a source tree that has inference.passage_choice (the trial copy), with the repository root and the
index-fix folder on PYTHONPATH for the cleaning functions. Never overwrites.
"""
import argparse
import ctypes
import gzip
import json
import re
import sqlite3
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from data.clean_vi_wikipedia import clean_text
from data.prepare_expanded_dataset import END_SECTIONS, normalized, paragraphs
from prepare_reference_corpus_lead import kept

from inference.grounding import strip_parentheses
from inference.passage_choice import (MAX_SENTENCE_WORDS, MIN_REST, _BRACKET, _FOREIGN, _squeeze, cut_short,
                                      is_closed, lowered, sentences)
from inference.retrieval import DISAMBIGUATION, article_names, proper_name, written

PER_ARTICLE = 400
KEEP = 5
_PARENTHESIS_END = re.compile(r"\s*\([^()]*\)$")
_LISTS = re.compile(r"\bcó thể\b")
_BULLET = " \t*#-–—•·:;\"'“”‘’«»"
# Words for a kind of place that may stand before a name in the title of what the name means.
KINDS = [kind.split() for kind in ("quần đảo", "thành phố", "thị trấn", "thị xã", "đảo", "huyện", "tỉnh", "xã",
                                   "phường", "quận", "sông", "núi", "hồ", "vịnh", "biển", "làng", "bang", "vùng",
                                   "nước", "nhà")]


def deep_rows(task):
    """[(place, kind, sentence)] for one article of the index."""
    article_id, title, text, opening, stored = task
    base = _PARENTHESIS_END.sub("", title).strip()
    names = sorted({tuple(lowered(name)) for name, _ in article_names(title, opening)[0]} - {()}, key=len, reverse=True)
    words = base.split()
    short = words[-1] if len(words) >= 2 and proper_name(base) and words[-1][:1].isupper() else None
    held = {_squeeze(strip_parentheses(part)) for body in stored for part in sentences(body)}
    cleaned, _ = clean_text(text)
    found, place = [], 0
    for paragraph in paragraphs(cleaned):
        if normalized(paragraph).strip(" =:") in END_SECTIONS:
            break
        if not kept(paragraph):
            continue
        for raw in sentences(paragraph):
            sentence = strip_parentheses(raw)
            got = lowered(sentence)
            if len(got) > MAX_SENTENCE_WORDS or not is_closed(sentence) or _BRACKET.search(sentence) \
                    or cut_short(sentence) or len(_FOREIGN.findall(sentence)) >= 2:
                continue
            kind = None
            for name in names:
                if tuple(got[:len(name)]) == name and len(got) >= len(name) + 1 + MIN_REST \
                        and sentence[:1].isalnum():
                    kind = "name"
                    break
            if kind is None and short is not None and sentence.startswith(short + " "):
                rest = sentence[len(short) + 1:].split()
                if len(rest) >= 1 + MIN_REST and rest[0][:1].isalpha() and rest[0][:1].islower():
                    kind = "short"
            if kind is None:
                continue
            key = _squeeze(sentence)
            if key in held:
                continue
            held.add(key)
            found.append((place, kind, sentence))
            place += 1
            if place >= PER_ARTICLE:
                return article_id, found
    return article_id, found


def is_listing(title, text):
    """Whether a page lists the things its name may mean instead of describing one."""
    if title.endswith(DISAMBIGUATION):
        return True
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    base = _PARENTHESIS_END.sub("", title).strip()
    return len(first) <= 200 and first.rstrip().endswith(":") and written(first).startswith(written(base)) \
        and _LISTS.search(first) is not None


def listed(text, name, resolve):
    """Ids of the pages that the lines of a listing page begin with: a title, or a redirect, that is the name
    with more after it ("Tết Nguyên Đán" for "Tết") or the name after a word for a kind of place ("Quần đảo
    Trường Sa"). A page whose name only holds the name further in ("Trương Quốc Khánh" for "Quốc khánh") is
    not something the name means."""
    wanted = written(name).split()
    found = []
    for line in text.splitlines()[1:]:
        words = line.strip(_BULLET).split()
        for size in range(min(len(words), 9), 0, -1):
            phrase = " ".join(words[:size]).strip(" ,.:;")
            key = written(phrase)
            target = resolve.get(key)
            if target is None:
                continue
            got = key.replace("(", " ").replace(")", " ").replace(",", " ").split()
            for kind in KINDS:
                if got[:len(kind)] == kind:
                    got = got[len(kind):]
                    break
            if got[:len(wanted)] == wanted:
                found.append(target)
            break
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="stop after this many rows of the export (a trial run)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sys.platform == "win32":  # below normal priority, inherited by the workers
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    began = time.perf_counter()
    index = sqlite3.connect(f"file:{(args.index / 'knowledge.sqlite').as_posix()}?mode=ro", uri=True)
    articles = {}
    for article_id, title, body, row, first in index.execute(
            "SELECT p.article_id,p.title,p.body,p.rowid,a.first_passage FROM passages p JOIN articles a "
            "ON a.article_id=p.article_id ORDER BY p.rowid"):
        entry = articles.setdefault(article_id, [title, None, []])
        if row == first:
            entry[1] = body
        entry[2].append(body)
    index.close()
    store = sqlite3.connect(f"file:{(args.index / 'names.sqlite').as_posix()}?mode=ro", uri=True)
    short_ids = {row[0] for row in store.execute("SELECT article_id FROM short")}
    print(f"index: {len(articles)} articles, short store: {len(short_ids)}; {time.perf_counter() - began:.0f} s",
          flush=True)

    output = sqlite3.connect(args.output)
    output.executescript(
        "CREATE TABLE deep (article_id TEXT, place INTEGER, kind TEXT, sentence TEXT, PRIMARY KEY (article_id, place)) "
        "WITHOUT ROWID;"
        "CREATE TABLE lengths (article_id TEXT PRIMARY KEY, characters INTEGER) WITHOUT ROWID;"
        "CREATE TABLE senses (written TEXT, rank INTEGER, article_id TEXT, title TEXT, characters INTEGER, how TEXT, "
        "PRIMARY KEY (written, rank)) WITHOUT ROWID;")
    titles, lengths, listings = {}, {}, []

    def tasks():
        with gzip.open(args.rows, "rt", encoding="utf-8") as stream:
            for number, line in enumerate(stream):
                if args.limit is not None and number >= args.limit:
                    break
                row = json.loads(line)
                article_id, title, text = row["id"], row["title"], row["text"]
                lengths[article_id] = len(text)
                titles[article_id] = title
                if is_listing(title, text):
                    listings.append((article_id, title, text))
                    continue
                entry = articles.get(article_id)
                if entry is not None and entry[1] is not None:
                    yield article_id, title, text, entry[1], entry[2]

    counts = {"articles": 0, "with sentences": 0, "name": 0, "short": 0}
    with Pool(args.workers) as pool:
        for article_id, found in pool.imap_unordered(deep_rows, tasks(), chunksize=64):
            counts["articles"] += 1
            if found:
                counts["with sentences"] += 1
                for _, kind, _ in found:
                    counts[kind] += 1
                output.executemany("INSERT INTO deep VALUES (?,?,?,?)",
                                   [(article_id, place, kind, sentence) for place, kind, sentence in found])
            if counts["articles"] % 20000 == 0:
                output.commit()
                print(f"  {counts['articles']} articles, {counts['name'] + counts['short']} sentences; "
                      f"{time.perf_counter() - began:.0f} s", flush=True)
    output.executemany("INSERT INTO lengths VALUES (?,?)", lengths.items())
    output.commit()
    print(f"deep: {counts}; pages {len(lengths)}; listing pages {len(listings)}; {time.perf_counter() - began:.0f} s",
          flush=True)

    # The things a shared name means.
    listing_ids = {article_id for article_id, _, _ in listings}
    holds = lambda article_id: article_id in titles and article_id not in listing_ids \
        and (article_id in articles or article_id in short_ids)
    resolve, by_base, by_place = {}, {}, {}
    for article_id, title in titles.items():
        if article_id in listing_ids:
            continue
        resolve.setdefault(written(title), article_id)
        base = _PARENTHESIS_END.sub("", title).strip()
        if base != title:
            by_base.setdefault(written(base), []).append(article_id)
        elif "," in title:
            by_place.setdefault(written(title.split(",")[0]), []).append(article_id)
    for source, target in store.execute("SELECT written,target FROM redirects"):
        resolve.setdefault(source, target)
    store.close()
    pages = {}
    for article_id, title, text in listings:
        base = _PARENTHESIS_END.sub("", title).strip() if title.endswith(DISAMBIGUATION) else title
        pages.setdefault(written(base), []).extend(listed(text, base, resolve))
    names = set(pages) | {name for name, ids in by_base.items() if len(ids) >= 2} \
        | {name for name, ids in by_place.items() if len(ids) >= 2}
    rows = 0
    for name in names:
        ranked = {}
        for how, ids in (("listed", pages.get(name, ())), ("base", by_base.get(name, ())),
                         ("place", by_place.get(name, ()))):
            for article_id in ids:
                if holds(article_id) and article_id not in ranked:
                    ranked[article_id] = how
        best = sorted(ranked, key=lambda article_id: (-lengths.get(article_id, 0), article_id))[:KEEP]
        output.executemany("INSERT INTO senses VALUES (?,?,?,?,?,?)",
                           [(name, rank, article_id, titles[article_id], lengths.get(article_id, 0), ranked[article_id])
                            for rank, article_id in enumerate(best)])
        rows += len(best)
    output.commit()
    output.close()
    print(f"senses: {len(names)} names, {rows} rows; {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()

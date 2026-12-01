"""Extract traceable Vietnamese narrative passages from two pinned public sources."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote, unquote, urlsplit

from data.wiki_prose import END_SECTIONS, normalize_source, prose_windows

DESIGN = Path("outputs/v3-expanded/design.json")
STORY_REV = "788ac05f83790a9fda27dfa8f2d449808ed1825e"
STORY_REVIEW = Path("docs/data/story-review.tsv")
WIKI_DIR = Path("artifacts/wiki-20231101-vi")
STORY_DIR = Path("artifacts/global-asp")
CANDIDATES = Path("artifacts/narrative-intake-v1")
SECTIONS = {
    "cốt truyện": "plot", "tóm tắt cốt truyện": "plot", "nội dung phim": "plot",
    "tiểu sử": "biography", "thân thế": "biography", "thời thơ ấu": "biography",
    "cuộc đời": "biography", "thời niên thiếu": "biography",
    "sự nghiệp": "career", "sự nghiệp thi đấu": "career", "sự nghiệp âm nhạc": "career",
    "lịch sử": "history", "lịch sử hoạt động": "history",
    "diễn biến": "event", "diễn biến chính": "event", "diễn biến trận đánh": "event",
    "quá trình hình thành": "process", "lịch sử hình thành": "process",
    "quá trình phát triển": "process", "lịch sử phát triển": "process",
}
SECTION_LINE = re.compile(r"^\s*(" + "|".join(SECTIONS) + r")\s*$", re.I | re.M)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def article_windows(row):
    """Keep one coherent, contiguous source passage per page. Never glue over gaps."""
    if not SECTION_LINE.search(row["text"]):
        return []
    source = normalize_source(row["text"])
    section = None
    start = offset = 0
    passages = []

    def flush(end):
        if section and end > start:
            windows, _, _ = prose_windows(source[start:end])
            for window in windows:
                lo, hi = window["source_span"]
                passages.append((section, start + lo, start + hi, window["text"]))

    for line in source.split("\n"):
        key = line.casefold().strip(" :")
        # A heading/list item is a hard boundary. Short quoted speech still
        # belongs to the source paragraph; the structural filter may omit it.
        heading = key in SECTIONS or (line and len(line) <= 100
                                      and line[-1] not in '.!?…”\'")»')
        if key in END_SECTIONS:
            flush(offset)
            section = None
            break
        if heading:
            flush(offset)
            section = key if key in SECTIONS else None
            start = offset + len(line) + 1
        offset += len(line) + 1
    flush(len(source))
    return passages


def wiki_candidate(row):
    windows = article_windows(row)
    if not windows:
        return None
    url = urlsplit(row["url"])
    if (url.scheme != "https" or url.netloc != "vi.wikipedia.org" or url.query or url.fragment
            or not url.path.startswith("/wiki/") or not row["id"].isdigit()
            or unquote(url.path[6:]).replace("_", " ") != row["title"].replace("_", " ")):
        return None
    section, lo, hi, body = max(windows, key=lambda w: len(w[3]))
    return dict(id="wiki-" + row["id"], article_id=row["id"], source="wikimedia/wikipedia",
                genre=SECTIONS[section], section=section, title=row["title"], url=row["url"],
                raw_sha256=sha(row["text"].encode()), source_span=[lo, hi], text=body,
                text_sha256=sha(body.encode()))


def extract(out, shards, stories):
    import csv
    import pyarrow.parquet as pq

    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = json.loads(DESIGN.read_bytes())["source"]
    files = [(shards / f["name"], f["sha256"]) for f in spec["files"]]
    for path, expected in files:
        if file_hash(path) != expected:
            raise ValueError(f"Source checksum mismatch: {path}")
    root = ["git", "-C", str(stories)]
    catalog_bytes = subprocess.check_output(root + ["show", f"{STORY_REV}:vi/README.md"])
    catalog = catalog_bytes.decode().splitlines()
    entries = subprocess.check_output(root + ["ls-tree", "-z", "--name-only", STORY_REV, "vi/"]).decode().split("\0")
    decisions = {row["id"]: row for row in csv.DictReader(STORY_REVIEW.read_text(encoding="utf-8").splitlines(), delimiter="\t")}
    listed = {p.split("/")[-1][:4] for p in entries if re.search(r"/\d{4}_", p)}
    if set(decisions) != listed:
        raise ValueError("Story decisions must cover every indexed source exactly once")
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        stage = Path(staging) / "data"
        stage.mkdir()
        with (stage / "candidates.jsonl").open("w", encoding="utf-8", newline="\n") as out_file:
            for path, _ in files:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=384):
                    for row in batch.to_pylist():
                        counts["wiki_scanned"] += 1
                        candidate = wiki_candidate(row)
                        if candidate:
                            write_row(out_file, candidate)
                            counts["wiki_candidates"] += 1
                print(path.name, dict(counts), flush=True)
            for path in sorted(p for p in entries if re.search(r"/\d{4}_", p)):
                sid = path.split("/")[-1][:4]
                decision = decisions[sid]
                counts["story_" + decision["decision"]] += 1
                if decision["decision"] != "candidate":
                    continue
                raw = subprocess.check_output(root + ["show", f"{STORY_REV}:{path}"])
                blocks = re.split(r"(?m)^##[ \t]*\r?$", raw.decode().strip())
                title = blocks[0].strip().removeprefix("# ")
                pages = [s.strip() for s in blocks[1:-1]]
                meta = dict(re.findall(r"(?m)^\* ([A-Za-z]+): (.+?)\s*$", blocks[-1]))
                credit = [s for s in catalog if s.startswith(sid + " | ")]
                if (len(credit) != 1 or "creativecommons.org/licenses/by/3.0/" not in credit[0]
                        or meta["License"] != "[CC-BY]" or meta["Language"] != "vi"
                        or not all(pages) or not pages or any("#" in page for page in pages)):
                    raise ValueError(f"Unsupported story structure/rights: {sid}")
                body = "\n\n".join(pages)
                write_row(out_file, dict(id="asp-" + sid, article_id=sid, title=title, text=body,
                          source="global-asp/global-asp", genre="translated_folktale",
                          author=meta["Text"], translator=meta["Translation"],
                          license="https://creativecommons.org/licenses/by/3.0/",
                          url=f"https://github.com/global-asp/global-asp/blob/{STORY_REV}/{quote(path)}",
                          raw_sha256=sha(raw), text_sha256=sha(body.encode())))
        write_json(stage / "receipt.json", dict(wikipedia=spec, story_revision=STORY_REV,
                   story_index_sha256=sha(catalog_bytes), counts=counts,
                   candidates_sha256=file_hash(stage / "candidates.jsonl")))
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=WIKI_DIR)
    parser.add_argument("--stories", type=Path, default=STORY_DIR)
    parser.add_argument("--output", type=Path, default=CANDIDATES)
    args = parser.parse_args()
    extract(args.output, args.shards, args.stories)

"""Build a new training split and keep the group's published v3 evaluation bytes."""
import argparse
from collections import Counter, deque
import csv
import json
from pathlib import Path
import re
import shutil
import statistics
import tempfile
import unicodedata
import zlib

from data.continuation_quality import normalized
from data.narrative_intake import CANDIDATES, file_hash, sha, write_json, write_row
from data.source_groups import SourceGroups
from data.vi_tokenizer import encode_document, load_text_tokenizer

V2 = Path("outputs/v2-grouped/manifest.json")
V3 = Path("outputs/v3-expanded/manifest-256.json")
OLD_V3 = Path("artifacts/reference-v3/splits")
OUT = Path("outputs/narrative-vi-20261201-v2")
WIKI_REVIEW = Path("docs/data/wiki-review.tsv")
EVALS = {
    "configs/continuation_eval.json": ("development", "acceptance", "regression"),
    "configs/continuation_fairytale_probe.json": ("prompts",),
}
OUTSIDE_SCOPE = re.compile(
    r"\b(?:quan hệ tình dục|khiêu dâm|phim người lớn|tự sát|tự tử|trận địa|bãi mìn|"
    r"phục kích|tiểu đoàn|thuốc nổ|tàu khu trục|tàu ngầm|thiết giáp|đại pháo)\b", re.I)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def title_key(title):
    return " ".join(unicodedata.normalize("NFC", title).casefold().split())


# Verified narrative relationship, recorded in docs/data/NARRATIVE_HANDOFF.md.
# Matching a person's name or stripping a Wikipedia qualifier is insufficient.
REVIEWED_FAMILIES = {"wiki-51784": "belle-and-beast", "wiki-2397637": "belle-and-beast"}


def anchors(words):
    """Winnow 16-word rolling fingerprints over 16 consecutive starts.

    An identical 31-word stretch contains a full common window. Hash collisions
    conservatively link extra articles. The body is never reconstructed from hashes.
    """
    width = 16
    mask = (1 << 64) - 1
    base = 1000003
    leading = pow(base, width, 1 << 64)
    queue, minima, found = deque(), deque(), set()
    value = 0
    for end, word in enumerate(words):
        token = zlib.crc32(word.encode()) + 1
        value = (value * base + token) & mask
        queue.append(token)
        if len(queue) > width:
            value = (value - queue.popleft() * leading) & mask
        if len(queue) != width:
            continue
        while minima and minima[-1][1] >= value:
            minima.pop()
        minima.append((end, value))
        while minima[0][0] <= end - width:
            minima.popleft()
        if end >= 2 * width - 2:
            found.add(minima[0][1])
    return found


def paragraph_keys(text):
    return {"p:" + sha(normalized(p).encode()) for p in text.splitlines() if len(p.strip()) >= 100}


def keys(row):
    body = normalized(row["text"])
    # Typed string keys and numeric window hashes occupy distinct namespaces.
    result = paragraph_keys(row["text"])
    source = row.get("source", "wikimedia/wikipedia")
    result.update((f"title:{source}:" + title_key(row["title"]), "body:" + sha(body.encode())))
    page_id = str(row["id"])
    source_id = "wiki-" + page_id if source == "wikimedia/wikipedia" and page_id.isdigit() else page_id
    if source_id in REVIEWED_FAMILIES:
        result.add("family:" + REVIEWED_FAMILIES[source_id])
    result.update(anchors(body.split()))
    return result


def references(old_v3):
    old_ids, old_train, protected, hashes = set(), set(), set(), {}
    for path, directory in ((V2, None), (V3, old_v3)):
        manifest = json.loads(path.read_bytes())
        for name, record in manifest["split"]["files"].items():
            file = Path(record["file"])
            if directory is not None:
                file = directory / file.name
            if file_hash(file) != record["sha256"]:
                raise ValueError(f"Historical split hash mismatch: {file}")
            hashes[f"{manifest['version']}/{name}"] = record["sha256"]
            for row in rows(file):
                old_ids.add(str(row["id"]))
                if name != "train":
                    protected.update(keys(row))
                else:
                    old_train.update(paragraph_keys(row["text"]))
    # v1 redistributed the same articles differently. Protect those splits too.
    manifest = json.loads(Path("outputs/ngay-2/manifest-v1.json").read_bytes())
    for name in ("val", "test"):
        record = manifest["split"]["files"][name]
        path = Path(record["file"])
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Historical split hash mismatch: {path}")
        hashes["v1/" + name] = record["sha256"]
        for row in rows(path):
            protected.update(keys(row))
    # Use the public probes exclusively as an exclusion index. Never export
    # their words, use their text to select a source, or print matching prompts.
    prompts = set()
    for file, parts in EVALS.items():
        path = Path(file)
        spec = json.loads(path.read_bytes())
        hashes[file] = file_hash(path)
        for part in parts:
            for item in spec[part]:
                prompt = normalized(item["prompt"])
                if not prompt:
                    raise ValueError("Empty evaluation prompt")
                prompts.add(" " + prompt + " ")
    return old_ids, old_train, protected, prompts, hashes


def select(records, old_ids, old_train, protected, prompts, decisions):
    groups, exclusions, known = SourceGroups(), {}, set()
    for i, row in enumerate(records):
        if row["id"] in known or sha(row["text"].encode()) != row["text_sha256"]:
            raise ValueError("Repeated candidate ID or modified candidate text")
        known.add(row["id"])
        markers = keys(row)
        groups.add(markers)
        padded_body = " " + normalized(row["text"]) + " "
        if row["id"] in decisions and decisions[row["id"]]["decision"] == "hold":
            exclusions[i] = "sample_review_hold"
        elif OUTSIDE_SCOPE.search(row["text"]):
            exclusions[i] = "outside_narrative_scope"
        elif row["source"] == "wikimedia/wikipedia" and row["article_id"] in old_ids:
            exclusions[i] = "historical_article_id"
        elif markers & protected:
            exclusions[i] = "protected_title_or_passage"
        elif markers & old_train:
            exclusions[i] = "historical_train_paragraph"
        elif any(prompt in padded_body for prompt in prompts):
            exclusions[i] = "protected_prompt"
    selected, review = [], []
    for indexes in groups.groups().values():
        representative = min(indexes, key=lambda i: (-len(records[i]["text"]), records[i]["id"]))
        conflict = any(i in exclusions for i in indexes)
        group_id = min(records[i]["id"] for i in indexes)
        for i in indexes:
            row = records[i]
            if conflict:
                reason = exclusions.get(i, "linked_to_excluded_article")
            elif i != representative:
                reason = "linked_copy"
            else:
                reason = "retain"
                selected.append(dict(row, group_id=group_id))
            review.append(dict(id=row["id"], title=row["title"], url=row["url"],
                               group_id=group_id, decision=reason,
                               raw_sha256=row["raw_sha256"], text_sha256=row["text_sha256"]))
    return selected, review


def build(candidates, old_v3, out, extra_protected=None):
    if out.exists():
        raise FileExistsError(out)
    receipt = json.loads((candidates / "receipt.json").read_bytes())
    if file_hash(candidates / "candidates.jsonl") != receipt["candidates_sha256"]:
        raise ValueError("Candidate receipt differs")
    decisions = {r["id"]: r for r in csv.DictReader(WIKI_REVIEW.read_text(encoding="utf-8").splitlines(), delimiter="\t")}
    records = list(rows(candidates / "candidates.jsonl"))
    if not decisions.keys() <= {r["id"] for r in records}:
        raise ValueError("Review contains unknown candidates")
    ids, old_train, protected, prompts, hashes = references(old_v3)
    if extra_protected:
        for row in rows(extra_protected):
            # C can build this private index locally without sharing evaluation text.
            for fingerprint in row["keys"]:
                if type(fingerprint) is int and 0 <= fingerprint < 2**64:
                    protected.add(fingerprint)
                elif isinstance(fingerprint, str) and re.fullmatch(r"(?:p:|body:)[0-9a-f]{64}", fingerprint):
                    protected.add(fingerprint)
                elif isinstance(fingerprint, str) and fingerprint.startswith("title:") and len(fingerprint) > 6:
                    protected.add(fingerprint)
                elif isinstance(fingerprint, str) and fingerprint in {"family:" + f for f in REVIEWED_FAMILIES.values()}:
                    protected.add(fingerprint)
                else:
                    raise ValueError("Unsupported private reference fingerprint")
            if row.get("wiki_article_id") is not None:
                if not str(row["wiki_article_id"]).isdigit():
                    raise ValueError("Invalid private Wikipedia article ID")
                ids.add(str(row["wiki_article_id"]))
        hashes["extra_protected_index"] = file_hash(extra_protected)
    selected, review = select(records, ids, old_train, protected, prompts, decisions)
    base = json.loads(V3.read_bytes())
    config = base["tokenizer"]
    tok = load_text_tokenizer(config["file"], expected_sha256=config["sha256"])
    special = config["special_token_ids"]
    counts, target_types, lengths = Counter(), Counter(), []
    context = base["batch_contract"]["context_length"]
    chars = windows = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        stage = Path(staging) / "bundle"
        (stage / "splits").mkdir(parents=True)
        with (stage / "review.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in review:
                write_row(stream, row)
        with (stage / "splits/train.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in sorted(selected, key=lambda r: sha(("narrative-v1:" + r["id"]).encode())):
                ids = encode_document(tok, row["text"], special)
                length = len(ids) - 1  # one EOS per source passage
                counts[row["genre"]] += 1
                target_types[row["genre"]] += length
                chars += len(row["text"])
                lengths.append(length)
                windows += (length + context - 1) // context
                write_row(stream, row)
        if not lengths:
            raise ValueError("No eligible training passages")
        targets = sum(lengths)
        files = {"train": dict(file=(out / "splits/train.jsonl").as_posix(), articles=len(lengths),
                 expected_targets_with_eos=targets, sha256=file_hash(stage / "splits/train.jsonl"))}
        for name in ("val", "test"):
            record = base["split"]["files"][name]
            shutil.copyfile(old_v3 / Path(record["file"]).name, stage / f"splits/{name}.jsonl")
            files[name] = dict(record, file=(out / f"splits/{name}.jsonl").as_posix())
        shutil.copyfile(config["file"], stage / "tokenizer.json")
        # Include only tokenizer fields the loader actually consumes; all paths are portable.
        manifest = dict(version=out.name, tokenizer=dict(file=(out / "tokenizer.json").as_posix(),
                        sha256=config["sha256"], vocab_size=config["vocab_size"], special_token_ids=special),
                        batch_contract=base["batch_contract"], split=dict(files=files),
                        sources=receipt, historical_reference_sha256=hashes,
                        private_reference_supplied=extra_protected is not None)
        packed_targets = ((targets + len(lengths) - 1) // (context * 32)) * context * 32
        stats = dict(candidate_rows=len(records), decision_counts=Counter(r["decision"] for r in review),
                     independent_retained_groups=len(lengths), by_genre=counts, targets_by_genre=target_types,
                     min_doc_targets=min(lengths), median_doc_targets=statistics.median(lengths),
                     max_doc_targets=max(lengths), body_tokens_per_1000_chars=(targets-len(lengths))*1000/chars,
                     document_targets=targets, windows=windows, padding_ignored=windows*context-targets,
                     document_eos_targets=len(lengths), roundtrip_documents=len(lengths),
                     packed_batch32=dict(targets=packed_targets, available=targets+len(lengths)-1,
                                         tail_dropped=targets+len(lengths)-1-packed_targets))
        write_json(stage / "stats.json", stats)
        write_json(stage / "manifest.json", manifest)
        stage.rename(out)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--old-v3", type=Path, default=OLD_V3)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--extra-protected", type=Path, help="Optional private family/passage fingerprint JSONL")
    args = parser.parse_args()
    build(args.candidates, args.old_v3, args.output, args.extra_protected)

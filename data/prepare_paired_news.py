"""Verify the supplied VnExpress handoff and recover its reviewed cohort offline."""
import argparse
import csv
import io
import json
from pathlib import Path
import stat
import zipfile

from data.newspaper_narrative import extract_narrative_article
from data.narrative_intake import file_hash, sha, write_json, write_row
from data.vi_tokenizer import encode_document, load_text_tokenizer

HANDOFF_SHA256 = "d939a0a1dcd426a09e8f3fda57033bb329ac04cf13dd3bbd99fe30fcce137864"
PREFIX = "VnExpress_100bai_42ungvien_20261202"


def unpack(archive, directory):
    if file_hash(archive) != HANDOFF_SHA256:
        raise ValueError("Handoff ZIP checksum differs")
    root = directory.resolve()
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist()) > 200_000_000:
            raise ValueError("Unexpected unpacked size")
        for member in z.infolist():
            target = (root / member.filename).resolve()
            if (not target.is_relative_to(root) or "\\" in member.filename
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError("Unsafe ZIP member")
        z.extractall(root)
    return root / PREFIX


def recover(archive, directory, tokenizer_path):
    root = unpack(archive, directory)
    read = {}
    for path in sorted((root / "news-prose-quality-review-20261201").glob("*-review.json")):
        for review in json.loads(path.read_bytes())["reviewed"]:
            sid = review["article_id"]
            if sid in read:
                raise ValueError("Duplicate original review")
            read[sid] = dict(review, inherited_review_file=path.relative_to(root).as_posix(),
                             inherited_review_sha256=file_hash(path))
    resolution_path = root / "news-prose-quality-review-20261201/severity-resolution.json"
    resolution = json.loads(resolution_path.read_bytes())
    for review in resolution["new_media_article_reviews"]:
        sid = review["article_id"]
        if sid in read:
            raise ValueError("Duplicate recovered review")
        read[sid] = dict(review, inherited_review_file=resolution_path.relative_to(root).as_posix(),
                        inherited_review_sha256=file_hash(resolution_path))
    revised = {r["article_id"]: r for r in resolution["source_error_assessments"]}
    candidate_ids = {r["article_id"] for r in csv.DictReader(io.StringIO(
        (root / "candidates-42.csv").read_text(encoding="utf-8-sig")))}
    originals = {}
    for relative in ("news-prose-batch-audit-20261201/articles.jsonl",
                     "news-media-r2-audit-20261201/new-articles.jsonl"):
        for line in (root / relative).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["article_id"] in originals:
                raise ValueError("Duplicate extracted article")
            originals[row["article_id"]] = row
    tokenizer = load_text_tokenizer(tokenizer_path)
    special = {s: tokenizer.token_to_id(s) for s in ("<bos>", "<eos>", "<pad>")}
    cohort, rejected_layouts = [], []
    for folder in sorted((root / "news-prose-batch-20261201").glob("article-*")):
        receipt = json.loads((folder / "receipt.json").read_bytes())
        selection = receipt["selection"]
        sid = selection["article_id"]
        raw = (folder / "capture").read_bytes()
        if sha(raw) != receipt["sha256"] or len(raw) != receipt["bytes"]:
            raise ValueError(f"Capture differs: {sid}")
        try:
            extracted = extract_narrative_article(raw.decode("utf-8"), selection["url"],
                                                  selection["section"], selection["title"])
        except ValueError as exc:
            if sid in originals:
                raise ValueError(f"Previously supported layout no longer extracts: {sid}") from exc
            rejected_layouts.append(dict(article_id=sid, reason=str(exc)))
            continue
        if sid not in originals or extracted != originals[sid]:
            raise ValueError(f"Re-extraction differs: {sid}")
        review = read[sid]
        if extracted["text_sha256"] != review["text_sha256"]:
            raise ValueError(f"Reading refers to different text: {sid}")
        if review.get("capture_sha256", receipt["sha256"]) != receipt["sha256"]:
            raise ValueError(f"Reading refers to different capture: {sid}")
        targets = len(encode_document(tokenizer, extracted["text"], special)) - 1
        if review.get("document_targets", targets) != targets:
            raise ValueError(f"Document target inventory differs: {sid}")
        effective = revised.get(sid, {}).get("revised_reading_decision", review["decision"])
        if (sid in candidate_ids) != effective.startswith("candidate_"):
            raise ValueError(f"Candidate CSV and reading disagree: {sid}")
        cohort.append(dict(extracted, id="vnexpress-" + sid, capture_sha256=receipt["sha256"],
            acquired_at=receipt["time"], stratum=selection["stratum"], inherited_review=review,
            severity_resolution=revised.get(sid), reading_decision=effective,
            document_targets=targets, handoff_sha256=HANDOFF_SHA256))
    if len(cohort) != 100 or len(rejected_layouts) != 20 or len(candidate_ids) != 42:
        raise ValueError("Unexpected cohort inventory")
    return root, cohort, rejected_layouts


def verification_record(root, cohort, holds):
    return dict(archive_sha256=HANDOFF_SHA256, captures_verified=120,
        reextracted_and_review_hash_verified=len(cohort), unsupported_layouts=holds,
        source_text_changed=False, extractor_sha256=file_hash(Path("data/newspaper_narrative.py")),
        metadata_sha256={p.relative_to(root).as_posix(): file_hash(p)
            for p in sorted(root.rglob("*")) if p.is_file()
            and not p.relative_to(root).as_posix().startswith("news-prose-batch-20261201/article-")},
        inherited_metadata_edits="Sender documented description edits to queue.json and coverage.json; actual received hashes recorded here. Original review body/capture hashes remain independently checked.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("artifacts/paired-news-cohort"))
    p.add_argument("--tokenizer", type=Path, default=Path("datasets/reviewed-narrative-20261202/accepted/tokenizer.json"))
    args = p.parse_args()
    root, cohort, holds = recover(args.archive, args.output / "handoff", args.tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cohort.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in cohort:
            write_row(stream, row)
    write_json(args.output / "verification.json", verification_record(root, cohort, holds))
    print(json.dumps(dict(rows=len(cohort), candidates=sum(r["reading_decision"].startswith("candidate_") for r in cohort))))

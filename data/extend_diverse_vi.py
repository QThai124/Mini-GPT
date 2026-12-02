"""Extend the verified 90M corpus with unused pages from the pinned Wikipedia dump."""
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

from data.build_diverse_vi import checked, fingerprint, protection
from data.build_narrative_corpus import OUT as REVIEWED, OUTSIDE_SCOPE, rows, title_key
from data.continuation_quality import normalized
from data.diverse_vi_sources import wiki_rows
from data.narrative_intake import file_hash, write_json, write_row
from data.vi_tokenizer import encode_document, load_text_tokenizer

BASE = Path("outputs/diverse-vi-mix")
OUT = Path("outputs/diverse-vi-100m")
LIMIT = 100_000_000


def main():
    print("Loading base manifest and tokenizer", flush=True)
    if OUT.exists():
        raise FileExistsError(OUT)
    manifest = json.loads((BASE / "manifest.json").read_bytes())
    stats = json.loads((BASE / "stats.json").read_bytes())
    tokenizer_config = manifest["tokenizer"]
    tokenizer = load_text_tokenizer(tokenizer_config["file"], expected_sha256=tokenizer_config["sha256"])
    matcher, excluded, protected_titles, old_paragraphs, short = protection()
    print("Evaluation protection ready", flush=True)
    for row in rows(REVIEWED / "review.jsonl"):
        if row["id"].startswith("wiki-"):
            excluded.add(row["id"][5:])
    train_record = manifest["split"]["files"]["train"]
    source = checked(Path(train_record["file"]), train_record["sha256"])
    seen, ids, urls = set(), set(), set()
    initial_targets = 0
    for row in rows(source):
        ids.add(row["id"])
        urls.add(row["url"])
        seen.add(fingerprint(normalized(row["text"])))
        seen.update(fingerprint(normalized(p)) for p in row["text"].splitlines() if len(p) >= 90)
        if row.get("article_id") is not None:
            excluded.add(str(row["article_id"]))
        initial_targets += row["document_targets"]
    if initial_targets != stats["targets"] or len(ids) != train_record["articles"]:
        raise ValueError("Base corpus inventory differs")
    print("Base inventory checked", initial_targets, len(ids), flush=True)
    added = count = windows = 0
    rejected, sources, topics = Counter(), Counter(), Counter()
    samples = []
    with tempfile.TemporaryDirectory(dir=OUT.parent) as directory:
        stage = Path(directory) / "build"
        (stage / "splits").mkdir(parents=True)
        train = stage / "splits/train.jsonl"
        shutil.copyfile(source, train)
        milestone = 0
        with train.open("a", encoding="utf-8", newline="\n") as stream:
            for row in wiki_rows(excluded):
                if row["id"] in ids or row["url"] in urls:
                    continue
                text = row["text"]
                body = normalized(text)
                key = fingerprint(body)
                paragraphs = {fingerprint(normalized(p)) for p in text.splitlines() if len(p) >= 90}
                if key in seen or paragraphs & seen or paragraphs & old_paragraphs:
                    rejected["duplicate_text_or_paragraph"] += 1
                    continue
                if (key in short or title_key(row["title"]) in protected_titles
                        or next(matcher.iter(" " + body + " "), None)):
                    rejected["protected"] += 1
                    continue
                if not body or OUTSIDE_SCOPE.search(text):
                    rejected["scope"] += 1
                    continue
                n = len(encode_document(tokenizer, text, tokenizer_config["special_token_ids"])) - 1
                if initial_targets + added + n > LIMIT:
                    rejected["budget"] += 1
                    continue
                row["document_targets"] = n
                write_row(stream, row)
                ids.add(row["id"])
                seen.add(key)
                seen.update(paragraphs)
                added += n
                count += 1
                windows += (n + 255) // 256
                sources[row["source"]] += n
                topics[row["topic"]] += n
                if len(samples) < 20:
                    samples.append(row)
                if added // 1_000_000 > milestone:
                    milestone = added // 1_000_000
                    print("total targets", initial_targets + added, flush=True)
                if LIMIT - initial_targets - added <= 100:
                    break
        if initial_targets + added < LIMIT - 100:
            raise ValueError("Insufficient eligible source text to reach the requested budget")
        for split, record in manifest["split"]["files"].items():
            if split != "train":
                shutil.copyfile(checked(Path(record["file"]), record["sha256"]), stage / f"splits/{split}.jsonl")
            record["file"] = (OUT / f"splits/{split}.jsonl").as_posix()
        train_record.update(sha256=file_hash(train), articles=len(ids),
                            expected_targets_with_eos=initial_targets + added)
        shutil.copyfile(checked(Path(tokenizer_config["file"]), tokenizer_config["sha256"]), stage / "tokenizer.json")
        tokenizer_config["file"] = (OUT / "tokenizer.json").as_posix()
        manifest.update(version=OUT.name, extension_parent_manifest_sha256=file_hash(BASE / "manifest.json"),
                        extension_policy="Unused pinned Wikipedia pages; same public-evaluation protection and prose filters.")
        stats["targets"] += added
        stats["new_targets"] += added
        stats["document_eos"] += count
        stats["windows"] += windows
        stats["ignored_padding"] += windows * 256 - added
        stats["tokens_by_source"] = dict(Counter(stats["tokens_by_source"]) + sources)
        stats["rows_by_source"]["wikimedia/wikipedia"] += count
        stats["tokens_by_topic"] = dict(Counter(stats["tokens_by_topic"]) + topics)
        stats["extension"] = dict(base_targets=initial_targets, added_targets=added, added_rows=count,
                                  rejected=dict(rejected), sample_review_status="automatically selected, pending human review")
        write_json(stage / "manifest.json", manifest)
        write_json(stage / "stats.json", stats)
        with (stage / "extension-samples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for sample in samples:
                write_row(stream, sample)
        stage.rename(OUT)
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

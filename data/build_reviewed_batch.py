"""Build the reviewed narrative lot from preserved source bytes."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import statistics
import tempfile

from data.narrative_intake import file_hash, sha, write_json, write_row
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from data.prepare_reviewed_batch import OUT, extract_body
from data.vi_tokenizer import encode_document, load_text_tokenizer

DECISIONS = Path("docs/data/reviewed-narrative-decisions.json")
BASE = Path("outputs/diverse-vi-100m/manifest.json")


def check_decisions(candidates, review, reference):
    ids = [row["id"] for row in candidates]
    decisions = review["decisions"]
    selected_ids = [row["id"] for row in decisions]
    if len(set(ids)) != len(ids) or len(set(selected_ids)) != len(selected_ids) or set(ids) != set(selected_ids):
        raise ValueError("Each candidate requires exactly one explicit review decision")
    conflicts = set(reference["matches"]) | set(reference["public_prompt_conflicts"])
    accepted_families = set()
    for row in decisions:
        if row["decision"] not in ("accept", "hold", "reject") or not row["reason"] or not row["family_id"]:
            raise ValueError("Incomplete content decision")
        if row["decision"] == "accept":
            if row["id"] in conflicts:
                raise ValueError(f"Accepted candidate conflicts with a reference: {row['id']}")
            if row["family_id"] in accepted_families:
                raise ValueError("Repeated accepted narrative family")
            accepted_families.add(row["family_id"])
    return {row["id"]: row for row in decisions}


def build(batch=OUT, decisions_path=DECISIONS, base_path=BASE, output=None):
    output = output or batch / "accepted"
    if output.exists():
        raise FileExistsError(output)
    candidate_path = batch / "candidates.jsonl"
    candidates = [json.loads(line) for line in candidate_path.read_text(encoding="utf-8").splitlines()]
    review = json.loads(decisions_path.read_bytes())
    reference = json.loads((batch / "reference-check.json").read_bytes())
    if file_hash(candidate_path) != reference["candidate_sha256"]:
        raise ValueError("Candidate bytes differ from the reference audit")
    decisions = check_decisions(candidates, review, reference)
    plan = json.loads((batch / "survey-plan.json").read_bytes())
    if {"asp-"+sid for sid in plan["selected_ids"]} != {row["id"] for row in candidates}:
        raise ValueError("Candidate IDs differ from the frozen survey")
    sources = {row["id"]: row for row in (
        json.loads(line) for line in (batch / "sources.jsonl").read_text(encoding="utf-8").splitlines())}
    if set(sources) != set(decisions):
        raise ValueError("Missing source record")
    base = json.loads(base_path.read_bytes())
    config = base["tokenizer"]
    tokenizer = load_text_tokenizer(config["file"], expected_sha256=config["sha256"])
    context = base["batch_contract"]["context_length"]
    counts, tokens_by_decision, lengths = Counter(), Counter(), []
    characters = windows = 0
    with tempfile.TemporaryDirectory(dir=batch) as directory:
        stage = Path(directory) / "accepted"
        stage.mkdir()
        with (stage / "train.jsonl").open("w", encoding="utf-8", newline="\n") as train, \
                (stage / "review.jsonl").open("w", encoding="utf-8", newline="\n") as decisions_file:
            for candidate in candidates:
                source = sources[candidate["id"]]
                raw = Path(source["raw_file"]).read_bytes()
                title, text, metadata = extract_body(raw)
                if (sha(raw) != source["raw_sha256"] or sha(text.encode()) != source["text_sha256"]
                        or text != candidate["text"] or title != candidate["title"]
                        or any(candidate[key] != value for key, value in source.items())
                        or metadata["Text"] != source["author"] or metadata["Translation"] != source["translator"]):
                    raise ValueError(f"Source or extracted content differs: {candidate['id']}")
                decision = decisions[candidate["id"]]
                count = len(encode_document(tokenizer, text, config["special_token_ids"]))-1
                counts[decision["decision"]] += 1
                tokens_by_decision[decision["decision"]] += count
                write_row(decisions_file, dict(source, **decision,
                    review_method=review["review_method"], reviewed_at=review["review_completed_at"],
                    document_targets=count, reference_matches=reference["matches"].get(candidate["id"], []),
                    protected_prompt_match_hashes=reference["public_prompt_conflicts"].get(candidate["id"], [])))
                if decision["decision"] == "accept":
                    write_row(train, dict(candidate, group_id=decision["family_id"],
                        family_id=decision["family_id"], review_decision="accept",
                        quality_flags=decision["quality_flags"], document_targets=count))
                    lengths.append(count)
                    characters += len(text)
                    windows += (count+context-1)//context
        if not lengths:
            raise ValueError("No accepted narrative documents")
        shutil.copyfile(config["file"], stage / "tokenizer.json")
        files = {"train": dict(file=(output/"train.jsonl").as_posix(), sha256=file_hash(stage/"train.jsonl"),
            articles=len(lengths), expected_targets_with_eos=sum(lengths))}
        for split in ("val", "test"):
            record = base["split"]["files"][split]
            if file_hash(Path(record["file"])) != record["sha256"]:
                raise ValueError(f"Evaluation reference differs: {split}")
            files[split] = record
        write_json(stage / "manifest.json", dict(version="reviewed-narrative-20261202",
            tokenizer=dict(config, file=(output/"tokenizer.json").as_posix()),
            batch_contract=base["batch_contract"], split=dict(files=files),
            base_manifest_sha256=file_hash(base_path), sources_sha256=file_hash(batch/"sources.jsonl"),
            review_decisions_sha256=file_hash(decisions_path), reference_audit_sha256=file_hash(batch/"reference-check.json"),
            private_reference_supplied=False, group_adoption_confirmed=False,
            purpose="A separately reviewed narrative lot; group chooses exposure and validates private references."))
        accepted_targets = sum(lengths)
        packed_available = accepted_targets+len(lengths)-1
        elapsed = (datetime.fromisoformat(review["review_completed_at"])-datetime.fromisoformat(plan["survey_started_at"])).total_seconds()
        stats = dict(candidate_rows=len(candidates), decision_rows=dict(counts), decision_targets=dict(tokens_by_decision),
            accepted_ratio=counts["accept"]/len(candidates), held_ratio=counts["hold"]/len(candidates),
            rejected_ratio=counts["reject"]/len(candidates), accepted_observed_families=len(lengths),
            group_scope="Reviewed plot families within the frozen lot and supplied public references; private confirmation pending.",
            document_targets=accepted_targets, document_eos=len(lengths), windows=windows,
            ignored_padding=windows*context-accepted_targets, dropped_document_targets=0,
            targets_per_document=dict(min=min(lengths), median=statistics.median(lengths), max=max(lengths)),
            body_tokens_per_1000_characters=1000*(accepted_targets-len(lengths))/characters,
            packed_batch32_context256=dict(available_targets=packed_available,
                full_batches=packed_available//8192, dropped_tail_targets=packed_available%8192),
            survey_and_preparation_elapsed_seconds=elapsed,
            effort_note="Elapsed wall time from survey selection to recorded review completion, including reading, records and tooling.",
            preserved_source_bodies=len(candidates), roundtrip_documents=len(candidates))
        write_json(stage / "stats.json", stats)
        stage.rename(output)
    dataset = NextTokenDataset("train", manifest_path=output/"manifest.json")
    scored = padding = 0
    for batch_tensors in build_dataloader(dataset, 4, seed=42):
        labels = batch_tensors["targets"]
        scored += int(labels.ne(-100).sum())
        padding += int(labels.eq(-100).sum())
    if scored != accepted_targets or padding != stats["ignored_padding"] or len(dataset) != windows:
        raise ValueError("Dataset/DataLoader inventory differs from the reviewed lot")
    write_json(output / "loader-check.json", dict(manifest_sha256=file_hash(output/"manifest.json"),
        rows=dataset.article_count, targets=scored, windows=len(dataset), ignored_padding=padding,
        context=dataset.context_length, full_loader_pass=True))
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=OUT)
    parser.add_argument("--decisions", type=Path, default=DECISIONS)
    parser.add_argument("--base-manifest", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.batch, args.decisions, args.base_manifest, args.output)

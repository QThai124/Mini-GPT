"""Rebuild two reviewed, equal packed-budget news pools from the private handoff."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import statistics

from data.narrative_intake import file_hash, write_json, write_row
from data.next_token_loader import build_dataloader
from data.packed_continuation_dataset import PackedContinuationDataset
from data.prepare_paired_news import HANDOFF_SHA256, recover, verification_record

DEFAULT_OUT = Path("datasets/paired-news-20261202")
BASE = Path("datasets/reviewed-narrative-20261202/accepted/manifest.json")


def validate_plan(rows, plan, audit):
    ids = {r["article_id"] for r in rows}
    if len(rows) != len(ids) or ids != set(plan["articles"]):
        raise ValueError("Plan must cover the exact recovered cohort")
    if plan["archive_sha256"] != HANDOFF_SHA256:
        raise ValueError("Plan refers to a different handoff")
    if audit["cohort_text_sha256"] != {r["id"]: r["text_sha256"] for r in rows}:
        raise ValueError("Reference audit refers to different source bodies")
    accepted = {}
    for arm in ("narrative", "control"):
        accepted[arm] = []
        for row in rows:
            decision = plan["articles"][row["article_id"]][arm]
            if decision["decision"] not in ("accept", "hold", "reject") or not decision["reason"]:
                raise ValueError("Incomplete explicit decision")
            if decision["decision"] == "accept":
                if not row["inherited_review"].get("full_body_read"):
                    raise ValueError("Accepted source lacks a full-body reading")
                if row["id"] in set(audit["conflicting_ids"]) | set(audit["mandatory_hold_ids"]):
                    raise ValueError(f"Accepted reference conflict: {row['id']}")
                if row["inherited_review"].get("source_errors") or row.get("severity_resolution"):
                    raise ValueError("Matched clean-source pools cannot silently admit a flagged body")
                accepted[arm].append(row)
    if {r["id"] for r in accepted["narrative"]} & {r["id"] for r in accepted["control"]}:
        raise ValueError("Article shared between arms")
    selected_ids = {r["id"] for arm in accepted.values() for r in arm}
    if any(set(pair) <= selected_ids for pair in audit["cohort_shared_phrase_pairs"]):
        raise ValueError("Accepted articles share a source phrase; family review required")
    return accepted


def inventory(dataset):
    """Count actual shifted targets and check every packed sample through the loader."""
    bos, eos = dataset.special_token_ids["<bos>"], dataset.special_token_ids["<eos>"]
    counts = Counter()
    hashes = set()
    for index in range(len(dataset)):
        sample = dataset[index]
        start = index * dataset.context_length
        if (sample["input_ids"].tolist() != dataset._token_ids[start:start+dataset.context_length].tolist()
                or sample["targets"].tolist() != dataset._token_ids[start+1:start+dataset.context_length+1].tolist()):
            raise ValueError("Packed next-token shift differs")
        key = tuple(sample["targets"].tolist())
        if key in hashes:
            raise ValueError("Duplicate target block within a pool")
        hashes.add(key)
    for batch in build_dataloader(dataset, batch_size=32, seed=42):
        x, y = batch["input_ids"], batch["targets"]
        if x.shape != y.shape or x.shape[1] != 256 or str(x.dtype) != "torch.int64":
            raise ValueError("Batch contract differs")
        counts["targets"] += int(y.numel())
        counts["ignored_padding"] += int((y == dataset.ignore_index).sum())
        counts["bos"] += int((y == bos).sum())
        counts["eos"] += int((y == eos).sum())
    if counts["targets"] != dataset.target_count or counts["ignored_padding"]:
        raise ValueError("Packed target count differs")
    return dict(counts, blocks=len(dataset), unique_target_blocks=len(hashes),
                dropped_tail_targets=dataset.dropped_tail_targets,
                full_loader_pass=True, shifted_labels_verified=True), hashes


def verify(output, plan_path, audit_path):
    """Check the existing local files against the recorded handoff before use."""
    receipt = json.loads((output / "loader-check.json").read_bytes())
    plan = json.loads(plan_path.read_bytes())
    if file_hash(plan_path.parent / "family-review.jsonl") != plan["family_review_sha256"]:
        raise ValueError("Family-review checksum differs")
    blocks = {}
    for arm in ("narrative", "control"):
        folder = output / arm
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        for path, field in ((plan_path, "plan_sha256"), (audit_path, "reference_audit_sha256"),
                            (folder / "sources.jsonl", "sources_sha256"),
                            (folder / "review.jsonl", "review_sha256")):
            if file_hash(path) != manifest[field]:
                raise ValueError(f"Checksum differs: {path}")
        train = manifest["split"]["files"]["train"]
        if Path(train["file"]).resolve() != (folder / "train.jsonl").resolve():
            raise ValueError(f"Unexpected train file for {arm}")
        dataset = PackedContinuationDataset(manifest_path=manifest_path, full_batch_size=1)
        actual, blocks[arm] = inventory(dataset)
        stats = json.loads((folder / "stats.json").read_bytes())
        if (stats != receipt["pools"][arm] or stats["packed"] != actual
                or actual["blocks"] != plan["packed_blocks"] or actual["targets"] < 32768):
            raise ValueError(f"Recorded packing differs for {arm}")
    if blocks["narrative"] & blocks["control"]:
        raise ValueError("Shared target blocks between arms")
    print("Verified both source pools and their recorded checksums.")


def build(archive, plan_path, audit_path, output=DEFAULT_OUT):
    for arm in ("narrative", "control"):
        if (output / arm / "train.jsonl").exists():
            raise FileExistsError(f"{output / arm / 'train.jsonl'} exists. Use --verify-only to check existing pools.")
    base = json.loads(BASE.read_bytes())
    plan = json.loads(plan_path.read_bytes())
    audit = json.loads(audit_path.read_bytes())
    if (file_hash(plan_path.parent/"family-review.jsonl") != plan["family_review_sha256"]
            or audit["archive_sha256"] != HANDOFF_SHA256):
        raise ValueError("Family review or audit input differs")
    root, rows, unsupported = recover(archive, Path("artifacts/paired-news-cohort/handoff"),
                                      Path(base["tokenizer"]["file"]))
    accepted = validate_plan(rows, plan, audit)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"extraction-check.json", verification_record(root, rows, unsupported))
    inventories, block_sets = {}, {}
    for arm, selected in accepted.items():
        folder = output / arm
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "sources.jsonl").open("w", encoding="utf-8", newline="\n") as sources, \
                (folder / "review.jsonl").open("w", encoding="utf-8", newline="\n") as reviews, \
                (folder / "train.jsonl").open("w", encoding="utf-8", newline="\n") as train:
            for row in rows:
                sid = row["article_id"]
                source = dict(id=row["id"], article_id=sid, url=row["url"], title=row["title"],
                    publisher="VnExpress", published=row["published"], section=row["section"],
                    stratum=row["stratum"], acquired_at=row["acquired_at"],
                    capture_sha256=row["capture_sha256"], text_sha256=row["text_sha256"],
                    handoff_sha256=HANDOFF_SHA256,
                    raw_member=f"{root.name}/news-prose-batch-20261201/article-{sid}/capture",
                    rights="Publisher copyright; private group source handoff, no public redistribution permission supplied")
                write_row(sources, source)
                review = row["inherited_review"]
                decision = plan["articles"][sid][arm]
                write_row(reviews, dict(id=row["id"], text_sha256=row["text_sha256"],
                    **decision, family_id="vnexpress-story-" + sid,
                    original_reading_decision=row["reading_decision"], genre=review["genre"],
                    reading_notes=review["notes"], source_errors=review.get("source_errors", []),
                    inherited_review_file=review["inherited_review_file"],
                    inherited_review_sha256=review["inherited_review_sha256"],
                    inherited_full_body_read=review["full_body_read"],
                    independent_grade=False, source_text_changed=False,
                    document_targets=row["document_targets"]))
                if decision["decision"] == "accept":
                    write_row(train, dict(source, text=row["text"], group_id="vnexpress-story-" + sid,
                        family_id="vnexpress-story-" + sid, split="train", review_decision="accept"))
        train_record = dict(file=(folder/"train.jsonl").as_posix(), sha256=file_hash(folder/"train.jsonl"),
            articles=len(selected), expected_targets_with_eos=sum(r["document_targets"] for r in selected))
        # Do not redirect or modify evaluation splits. Parent runner owns its evaluation manifest.
        manifest = dict(version="paired-news-20261202-" + arm, tokenizer=base["tokenizer"],
            batch_contract=base["batch_contract"], split=dict(files=dict(train=train_record)),
            archive_sha256=HANDOFF_SHA256, plan_sha256=file_hash(plan_path),
            sources_sha256=file_hash(folder/"sources.jsonl"), review_sha256=file_hash(folder/"review.jsonl"),
            reference_audit_sha256=file_hash(audit_path), private_group_confirmation=False,
            experiment_ready=False, purpose="Controlled continuation source pool; group must validate private references and approve adoption.",
            packing=dict(context_length=256, full_batch_size=1, policy="concatenate complete BOS/body/EOS encodings; drop final short target block"))
        write_json(folder/"manifest.json", manifest)
        dataset = PackedContinuationDataset(manifest_path=folder/"manifest.json", full_batch_size=1)
        actual, block_sets[arm] = inventory(dataset)
        if actual["blocks"] != plan["packed_blocks"] or actual["targets"] < 32768:
            raise ValueError("Pool differs from the locked target budget")
        lengths = [r["document_targets"] for r in selected]
        dates = [datetime.fromisoformat(r["published"]).date().toordinal() for r in selected]
        stats = dict(articles=len(selected), document_targets=sum(lengths),
            packed=actual, document_length=dict(min=min(lengths), median=statistics.median(lengths), max=max(lengths)),
            publisher=dict(VnExpress=len(selected)), sections=dict(Counter(r["section"] for r in selected)),
            publication_years=dict(Counter(r["published"][:4] for r in selected)),
            publication_dates=dict(min=datetime.fromordinal(min(dates)).date().isoformat(),
                median=datetime.fromordinal(int(statistics.median(dates))).date().isoformat(),
                max=datetime.fromordinal(max(dates)).date().isoformat()),
            source_error_flagged_articles=sum(bool(r["inherited_review"].get("source_errors")) for r in selected),
            original_42_decisions=dict(Counter(plan["articles"][r["article_id"]][arm]["decision"]
                for r in rows if r["reading_decision"].startswith("candidate_"))),
            cohort_decisions=dict(Counter(plan["articles"][r["article_id"]][arm]["decision"] for r in rows)),
            unsupported_layouts_held=len(unsupported), source_text_changed=False,
            body_tokens_per_1000_characters=1000*(sum(lengths)-len(selected))/sum(len(r["text"]) for r in selected))
        write_json(folder/"stats.json", stats)
        inventories[arm] = stats
    if block_sets["narrative"] & block_sets["control"]:
        raise ValueError("Shared target blocks between arms")
    write_json(output/"loader-check.json", dict(pools=inventories, cross_arm_shared_target_blocks=0,
        parent_evaluation_splits_modified=False, model_training_run=False))
    print(json.dumps({arm: value["packed"] for arm, value in inventories.items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    p.add_argument("--plan", type=Path, default=DEFAULT_OUT/"selection.json")
    p.add_argument("--audit", type=Path, default=DEFAULT_OUT/"reference-check.json")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    if a.verify_only:
        verify(a.output, a.plan, a.audit)
    else:
        build(a.archive, a.plan, a.audit, a.output)

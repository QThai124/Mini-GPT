"""Audit the handoff cohort against available references without exporting prompts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from data.audit_reviewed_batch import phrase_index, scan
from data.continuation_quality import normalized
from data.narrative_intake import file_hash, sha, write_json
from data.prepare_paired_news import HANDOFF_SHA256, PREFIX


def finish(cohort_path, raw_audit_path, handoff_root, group_root, samples_path, output):
    rows = [json.loads(l) for l in cohort_path.read_text(encoding="utf-8").splitlines()]
    raw = json.loads(raw_audit_path.read_bytes())
    if file_hash(raw_audit_path.parent/"candidates.jsonl") != raw["candidate_sha256"]:
        raise ValueError("Reference scan input differs")
    scanned = [json.loads(l) for l in (raw_audit_path.parent/"candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    if scanned != rows:
        raise ValueError("Cohort changed since reference scanning")
    hashes = dict(raw["reference_sha256"])
    hits, short_hits = defaultdict(list), defaultdict(list)
    # Existing group policy excludes full normalized evaluation prefixes >=6 words.
    # The 2/3-word regression starters remain in the audit as generic phrase hits.
    prompt_records = []
    for relative, parts in (("configs/continuation_eval.json", ("development", "acceptance", "regression")),
                            ("configs/continuation_fairytale_probe.json", ("prompts",))):
        path = group_root / relative
        if file_hash(path) != hashes[relative]:
            raise ValueError("Public exclusion index changed since reference scan")
        spec = json.loads(path.read_bytes())
        prompt_records.extend(item for part in parts for item in spec[part])
    hashes["supplied_development_samples"] = file_hash(samples_path)
    samples = json.loads(samples_path.read_bytes())
    prompt_records.extend(samples)
    for item in prompt_records:
        prompt = normalized(item["prompt"])
        if not prompt:
            raise ValueError("Empty exclusion prompt")
        digest = sha(prompt.encode())
        for row in rows:
            body = " " + normalized(row["text"]) + " "
            if " " + prompt + " " in body:
                dest = hits if len(prompt.split()) >= 6 else short_hits
                evidence = dict(sha256=digest, words=len(prompt.split()))
                if evidence not in dest[row["id"]]:
                    dest[row["id"]].append(evidence)
            # Generated completions are only an additional exclusion string;
            # never used as source, selection targets or quality improvements.
            generated = normalized(item.get("text", ""))
            if len(generated.split()) >= 16 and " " + generated + " " in body:
                hits[row["id"]].append(dict(sha256=sha(generated.encode()), kind="supplied_completion"))
    matcher, exact = phrase_index(rows)
    cohort_pairs = set()
    for row in rows:
        for _, (ids, _) in matcher.iter(" " + normalized(row["text"]) + " "):
            for sid in ids:
                if sid != row["id"]:
                    cohort_pairs.add(tuple(sorted((sid, row["id"]))))
    group_path = handoff_root / "news-story-relations-r2-20261201/train-groups.jsonl"
    groups = [json.loads(l) for l in group_path.read_text(encoding="utf-8").splitlines()]
    summary = json.loads((group_path.parent/"summary.json").read_bytes())
    if file_hash(group_path) != summary["train_groups_sha256"]:
        raise ValueError("Supplied TRAIN relationship groups differ")
    train_hits = defaultdict(list)
    for group in groups:
        for old in group["rows"]:
            body = normalized(old["text"])
            found = set(exact.get(sha(body.encode()), ()))
            for _, (ids, _) in matcher.iter(" " + body + " "):
                found.update(ids)
            for sid in found:
                train_hits[sid].append(dict(group_id=group["old_group_id"], row_id=old["id"]))
    conflicting = set(raw["matches"]) | set(hits) | set(train_hits)
    # Retain the inherited exclusion even if that full original TRAIN file is unavailable here.
    inherited_conflicts = [r["id"] for r in rows if r["reading_decision"] == "exclude_overlap"]
    conflicting.update(inherited_conflicts)
    protected_leads = summary["protected_matches"]
    result = dict(archive_sha256=HANDOFF_SHA256,
        cohort_text_sha256={r["id"]: r["text_sha256"] for r in rows},
        available_reference_rows=raw["reference_rows"], reference_sha256=hashes,
        raw_reference_audit_sha256=file_hash(raw_audit_path),
        shared_16_word_or_exact_matches=raw["matches"],
        full_prompt_or_completion_conflicts=dict(hits),
        generic_short_regression_phrase_hits=dict(short_hits),
        prompt_policy="Full normalized prefixes >=6 words, as in group prepare_continuation_prose; shorter hits recorded, not interpreted as memorized examples.",
        supplied_train_groups_sha256=file_hash(group_path), supplied_train_groups=len(groups),
        supplied_train_rows=sum(len(g["rows"]) for g in groups), supplied_train_text_matches=dict(train_hits),
        inherited_train_overlap_exclusions=inherited_conflicts,
        cohort_shared_phrase_pairs=sorted(cohort_pairs),
        inherited_protected_family_leads=protected_leads,
        mandatory_hold_ids=sorted({"vnexpress-"+sid for hit in protected_leads for sid in hit["candidate_ids"]}),
        conflicting_ids=sorted(conflicting), private_references_supplied=False,
        full_parent_320942_rows_scanned_locally=False,
        limits="Available full v1/v2/v3/background references and 328 supplied parent TRAIN rows checked. The complete parent TRAIN, current private heldouts and paraphrased families need C's independent confirmation. No evaluation content exported.")
    write_json(output, result)
    print(json.dumps(dict(conflicting_ids=sorted(conflicting), generic_short_hits=len(short_hits))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, default=Path("artifacts/paired-news-cohort/cohort.jsonl"))
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--group-root", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--reuse-scan", action="store_true")
    p.add_argument("--output", type=Path, default=Path("datasets/paired-news-20261202/reference-check.json"))
    a = p.parse_args()
    out = Path("artifacts/paired-news-reference")
    if not a.reuse_scan:
        out.mkdir(parents=True, exist_ok=True)
        (out/"candidates.jsonl").write_bytes(a.cohort.read_bytes())
        scan([json.loads(l) for l in a.cohort.read_text(encoding="utf-8").splitlines()], a.reference_root, a.group_root, out)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    finish(a.cohort, out/"reference-check.json", Path("artifacts/paired-news-cohort/handoff")/PREFIX,
           a.group_root, a.samples, a.output)

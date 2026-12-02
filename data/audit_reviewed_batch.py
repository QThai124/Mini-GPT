"""Check the frozen survey against supplied training data and public protection indices."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import ahocorasick

from data.continuation_quality import normalized
from data.narrative_intake import file_hash, sha, write_json, write_row
from data.prepare_reviewed_batch import OUT

ALIASES = re.compile(r"\b(?:Wangari|Maathai|Simbegwire|Magozwe|Sakima|Khalai|Tingi|Nozibele|Vusi|Apiyo|Odongo)\b", re.I)


def phrase_index(records):
    phrases = defaultdict(set)
    exact = defaultdict(set)
    for row in records:
        body = normalized(row["text"])
        exact[sha(body.encode())].add(row["id"])
        words = body.split()
        for start in range(0, len(words)-15, 8):
            phrases[" " + " ".join(words[start:start+16]) + " "].add(row["id"])
    if not phrases:
        return None, exact
    matcher = ahocorasick.Automaton()
    for phrase, ids in phrases.items():
        matcher.add_word(phrase, (tuple(sorted(ids)), sha(phrase.encode())))
    matcher.make_automaton()
    return matcher, exact


def scan(records, reference_root, group_root, out):
    matcher, exact = phrase_index(records)
    references = []
    for relative in ("outputs/ngay-2/manifest-v1.json", "outputs/v2-grouped/manifest.json",
                     "outputs/v3-expanded/manifest-256.json", "outputs/diverse-vi-100m/manifest.json"):
        manifest_path = reference_root / relative
        manifest = json.loads(manifest_path.read_bytes())
        for split, record in manifest["split"]["files"].items():
            if relative.endswith("diverse-vi-100m/manifest.json") and split != "train":
                continue
            path = reference_root / record["file"]
            if relative.endswith("v3-expanded/manifest-256.json"):
                path = reference_root / "artifacts/reference-v3/splits" / path.name
            references.append((manifest["version"] + "/" + split, split != "train", path, record["sha256"]))
    matches = defaultdict(list)
    hashes, counts, entity_counts = {}, {}, defaultdict(int)
    context = Path("tmp/reviewed-family-context.jsonl")
    context.parent.mkdir(exist_ok=True)
    with context.open("w", encoding="utf-8", newline="\n") as contexts:
        for label, protected, path, digest in references:
            if file_hash(path) != digest:
                raise ValueError(f"Historical reference checksum differs: {path}")
            hashes[label] = digest
            count = 0
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    body = normalized(row["text"])
                    body_hash = sha(body.encode())
                    hits = {sid: "exact_body" for sid in exact.get(body_hash, ())}
                    for _, (ids, phrase_hash) in (matcher.iter(" " + body + " ") if matcher is not None else ()):
                        for sid in ids:
                            hits.setdefault(sid, "shared_16_word_phrase:" + phrase_hash)
                    for sid, evidence in hits.items():
                        matches[sid].append(dict(reference=label, protected=protected,
                            id=row["id"], url=row["url"], evidence=evidence))
                    if not protected and (ALIASES.search(row["text"]) or
                            ("tom" in body.split() and "chuối" in body)):
                        aliases = sorted({m.group().casefold() for m in ALIASES.finditer(row["text"])})
                        if not aliases:
                            aliases = ["tom-and-bananas"]
                        for alias in aliases:
                            entity_counts[alias] += 1
                        write_row(contexts, dict(reference=label, aliases=aliases, **row))
                    count += 1
            counts[label] = count
            print("REFERENCE", label, count, flush=True)
    # Public prompts are used only as an exclusion index. Their text is never exported.
    prompt_hits = defaultdict(list)
    for relative, parts in (("configs/continuation_eval.json", ("development", "acceptance", "regression")),
                            ("configs/continuation_fairytale_probe.json", ("prompts",))):
        path = group_root / relative
        spec = json.loads(path.read_bytes())
        hashes[relative] = file_hash(path)
        for part in parts:
            for item in spec[part]:
                prompt = normalized(item["prompt"])
                if not prompt:
                    raise ValueError("Empty public protection prompt")
                for row in records:
                    if " " + prompt + " " in " " + normalized(row["text"]) + " ":
                        prompt_hits[row["id"]].append(sha(prompt.encode()))
    result = dict(candidate_rows=len(records), candidate_sha256=file_hash(out / "candidates.jsonl"),
        reference_sha256=hashes, reference_rows=counts,
        matches=dict(matches), public_prompt_conflicts=dict(prompt_hits),
        entity_context_counts=dict(entity_counts), entity_context_file=context.as_posix(),
        entity_note="Name occurrences are clues for review; a shared person alone does not prove the same story.",
        private_reference_supplied=False,
        limitation="Checks cover supplied public references; paraphrased families require content review and private indices require the group's confirmation.")
    write_json(out / "reference-check.json", result)
    print("REFERENCE AUDIT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--group-root", type=Path, required=True)
    parser.add_argument("--batch", type=Path, default=OUT)
    args = parser.parse_args()
    records = [json.loads(line) for line in (args.batch / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    scan(records, args.reference_root, args.group_root, args.batch)

"""Record source-matching limits and map supplied diagnostic tags to source roles."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from data.continuation_quality import words
from data.narrative_intake import file_hash, sha, write_json

OUT = Path("datasets/paired-news-20261202")
ROLES = re.compile(r"\b(?:ông|bà|anh|chị|cô|chú|bác|bố|mẹ|cha|con|vợ|chồng)\b", re.I)


def profile(output=OUT):
    result = {}
    for arm in ("narrative", "control"):
        folder = output/arm
        manifest = json.loads((folder/"manifest.json").read_bytes())
        train_path = Path(manifest["split"]["files"]["train"]["file"])
        if file_hash(train_path) != manifest["split"]["files"]["train"]["sha256"]:
            raise ValueError("Selected train differs")
        rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines()]
        review = {r["id"]: r for r in (json.loads(l) for l in (folder/"review.jsonl").read_text(encoding="utf-8").splitlines())}
        body = "\n".join(r["text"] for r in rows)
        count = len(words(body))
        result[arm] = dict(train_sha256=file_hash(train_path),
            genres=dict(Counter(review[r["id"]]["genre"] for r in rows)),
            word_units=count, role_terms=len(ROLES.findall(body)),
            role_terms_per_1000_word_units=1000*len(ROLES.findall(body))/count,
            first_person_toi_per_1000_word_units=1000*words(body).count("tôi")/count,
            measurement_limits="Vietnamese whitespace/regex word units and kinship/pronoun counts are descriptive proxies, not NER counts or judgments of participant consistency.")
    write_json(output/"matching.json", dict(pools=result,
        exact_matches=["publisher VnExpress", "tokenizer SHA-256", "context 256", "32768 actual packed targets", "zero recorded source-error flags"],
        approximate_matches=["publication period", "document length"],
        residual_differences=["Narrative 15 household/15 journey/2 opinion; control 9 household/1 journey/18 opinion.",
            "Narrative publication median 2026-10-12, control 2026-02-27; these are not date-matched pairs.",
            "Narrative document median 971 targets, control 1150.5; source article count and BOS/EOS target counts differ.",
            "Four accepted narrative bodies mix reported events/personal scenes with exposition; this pool is not pure fiction or pure first-person narrative.",
            "Topic, discourse form, entity density and publication recency can confound a subsequent comparison."],
        selection_basis="Same supplied 120-capture survey and inherited full-body reads. Exclude known families/protected leads and flagged sources, preserve whole bodies. Keep 32 clean narrative articles. Select 28 clean expository articles, replacing the 1755-target 2025 policy article with the 1272-target November 2024 culture article to match 128 packed blocks.",
        independent_matching_approval=False, experiment_admission_created=False))


def map_errors(errors_path, samples_path, output=OUT):
    analysis = json.loads(errors_path.read_bytes())
    samples = json.loads(samples_path.read_bytes())
    if analysis["source_samples_sha256"] != file_hash(samples_path):
        raise ValueError("Diagnostic samples checksum differs")
    by_id = {r["id"]: r for r in samples}
    if len(by_id) != len(samples) or {r["id"] for r in analysis["rows"]} != set(by_id):
        raise ValueError("Diagnostic case IDs differ")
    for row in analysis["rows"]:
        if sha(by_id[row["id"]]["text"].encode()) != row["source_text_sha256"]:
            raise ValueError("Diagnostic source text differs")
    write_json(output/"error-source-map.json", dict(
        analysis_sha256=file_hash(errors_path), source_samples_sha256=file_hash(samples_path),
        verified_cases=len(samples), supplied_counts=analysis["counts"],
        mapping=[
            dict(tags=["participant_drift", "ambiguous_reference"],
                source_role="Named household/family scenes and travel stories with explicitly introduced speakers/actions.",
                limit="More entities can also make reference harder; admission is not evidence of improved generation."),
            dict(tags=["topic_drift", "event_drift", "causal_disconnect"],
                source_role="Unspliced full bodies preserve event order, motives, consequences and scene transitions.",
                limit="Genre labels do not establish causal effects; topic and period remain confounded."),
            dict(tags=["reporting_voice_shift"],
                source_role="Retain actual source voice; two opinion/personal-scene bodies add some first-person narration, while most news still has reporter voice.",
                limit="This pool does not directly solve first-person continuation. The expository control tests the data-form hypothesis, and B must diagnose generation/model causes."),
            dict(tags=["incoherent_utterance"],
                source_role="Hash-verified full-body readings, entity/time holds and recorded source-error exclusion.",
                limit="Correct source text and loader tests do not prove coherent model output.")],
        raw_prompts_or_generated_answers_exported=False, new_model_outputs_generated=False,
        historical_scores_changed=False, background100m_used_as_source_arm=False,
        scope_decision="Keep broad background unchanged; the two news pools are the controlled source arms, with separate group admission."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--errors", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    a = p.parse_args()
    profile(a.output)
    map_errors(a.errors, a.samples, a.output)

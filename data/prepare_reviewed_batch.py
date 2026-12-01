"""Freeze a catalogue-selected survey and preserve the pinned original source bytes."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

from data.narrative_intake import STORY_REV, sha, write_json, write_row

OUT = Path("datasets/reviewed-narrative-20261202")
INDEX_SHA = "29d6f5c6c75ffae1fabb1fc5d5a60c56a129aa610c504693def01f16ef1648b1"


def extract_body(raw):
    blocks = re.split(r"(?m)^##[ \t]*\r?$", raw.decode("utf-8").strip())
    if len(blocks) < 3:
        raise ValueError("Unsupported story page structure")
    title = blocks[0].strip().removeprefix("# ")
    pages = [part.strip() for part in blocks[1:-1]]
    metadata = dict(re.findall(r"(?m)^\* ([A-Za-z]+): (.+?)\s*$", blocks[-1]))
    if (not pages or not all(pages) or any("#" in page for page in pages)
            or metadata["Language"] != "vi" or metadata["License"] != "[CC-BY]"):
        raise ValueError("Unsupported layout, language or rights")
    return title, "\n\n".join(pages), metadata


def prepare(repository, out=OUT):
    if out.exists():
        raise FileExistsError(out)
    command = ["git", "-C", str(repository)]
    index = subprocess.check_output(command + ["show", f"{STORY_REV}:vi/README.md"])
    if sha(index) != INDEX_SHA:
        raise ValueError("Pinned source catalogue differs")
    prior = Path("docs/data/story-review.tsv")
    survey = [row["id"] for row in csv.DictReader(prior.read_text(encoding="utf-8").splitlines(), delimiter="\t")
              if row["decision"] == "not_selected"]
    names = subprocess.check_output(command + ["ls-tree", "-rz", "--name-only", STORY_REV, "vi/"]).decode().split("\0")
    paths = {name.split("/")[-1][:4]: name for name in names if re.search(r"/\d{4}_", name)}
    lines = index.decode().splitlines()
    for sid in survey:
        entries = [line for line in lines if line.startswith(sid + " | ")]
        if len(entries) != 1 or "https://creativecommons.org/licenses/by/3.0/" not in entries[0]:
            raise ValueError(f"Missing CC BY catalogue entry: {sid}")
    out.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    write_json(out / "survey-plan.json", dict(
        source_repository="global-asp/global-asp", revision=STORY_REV, index_sha256=INDEX_SHA,
        historical_decisions_sha256=sha(prior.read_bytes()), selected_ids=survey,
        selected_before_body_read=True, selection_basis="All prior not_selected CC BY entries in the pinned Vietnamese catalogue.",
        purpose="Coherent subjects, characters, cause/effect and dialogue in Vietnamese prose.",
        survey_started_at=started))
    (out / "raw").mkdir()
    (out / "source_index.md").write_bytes(index)
    commit_at = subprocess.check_output(command + ["show", "-s", "--format=%cI", STORY_REV], text=True).strip()
    with (out / "sources.jsonl").open("w", encoding="utf-8", newline="\n") as sources, \
            (out / "candidates.jsonl").open("w", encoding="utf-8", newline="\n") as candidates:
        for sid in survey:
            path = paths[sid]
            raw = subprocess.check_output(command + ["show", f"{STORY_REV}:{path}"])
            title, body, metadata = extract_body(raw)
            raw_path = out / "raw" / f"{sid}.md"
            raw_path.write_bytes(raw)
            url = f"https://github.com/global-asp/global-asp/blob/{STORY_REV}/{quote(path)}"
            source = dict(id="asp-" + sid, source="global-asp/global-asp", title=title,
                url=url, source_path=path, revision=STORY_REV, raw_file=raw_path.as_posix(),
                raw_sha256=sha(raw), text_sha256=sha(body.encode()), author=metadata["Text"],
                translator=metadata["Translation"], license="https://creativecommons.org/licenses/by/3.0/",
                source_commit_at=commit_at, original_publication_date=None,
                original_publication_date_status="Not supplied in source metadata",
                acquired_at=started, acquisition="Read pinned Git object from the previously downloaded local source repository",
                original_network_download_at=None, original_network_download_status="Historical download time unavailable")
            write_row(sources, source)
            write_row(candidates, dict(source, text=body, genre="reviewed_narrative", topic="van_ke_da_doc"))
    print("SURVEY", len(survey), out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    prepare(args.stories, args.output)

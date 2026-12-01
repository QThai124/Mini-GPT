"""Recreate the group's v1/v2 reference splits from the pinned Wikipedia files."""
import argparse
import json
from pathlib import Path
import tempfile

import pyarrow.parquet as pq

from data.clean_vi_wikipedia import clean_text
from data.narrative_intake import DESIGN, WIKI_DIR, file_hash, sha, write_json


def restore(shards):
    spec = json.loads(DESIGN.read_bytes())["source"]
    splits = [json.loads(Path(p).read_bytes())["splits"] for p in (
        "outputs/ngay-2/splits/manifest-chia-tap.json", "outputs/v2-grouped/splits/manifest-chia-tap.json")]
    wanted = {sid for split in splits for rec in split.values() for sid in rec["article_ids"]}
    articles = {}
    for rec in spec["files"]:
        path = shards / rec["name"]
        if file_hash(path) != rec["sha256"]:
            raise ValueError(f"Incorrect source shard: {path}")
        batch = next(pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["id", "url", "title", "text"]))
        for row in batch.to_pylist():
            if row["id"] in wanted:
                row["text"], _ = clean_text(row["text"])
                articles[row["id"]] = row
    if articles.keys() != wanted:
        raise ValueError("The input pool does not contain all archived article IDs")
    for directory, split in zip(("outputs/ngay-2/splits", "outputs/v2-grouped/splits"), splits):
        for rec in split.values():
            path = Path(directory) / rec["file"]
            raw = "".join(json.dumps(articles[i], ensure_ascii=False) + "\n" for i in rec["article_ids"]).encode()
            if sha(raw) != rec["sha256"]:
                raise ValueError(f"Reconstructed bytes differ for {path}")
            if path.exists():
                if file_hash(path) != rec["sha256"]:
                    raise ValueError(f"Existing reference differs: {path}")
                continue
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                tmp = Path(temp) / path.name
                tmp.write_bytes(raw)
                tmp.rename(path)
    source = shards / "source.json"
    if source.exists() and json.loads(source.read_bytes()) != spec:
        raise ValueError("Existing shard receipt differs")
    if not source.exists():
        write_json(source, spec)
    print("Verified historical v1/v2 reference bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=WIKI_DIR)
    restore(parser.parse_args().shards)

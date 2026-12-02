"""Package verified corpus bytes in deterministic, checksum-protected gzip shards."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

from data.restore_diverse_vi import PACKAGE, digest, local_path

CHUNK_BYTES = 60 * 1024 * 1024
MANIFEST = Path("outputs/diverse-vi-100m/manifest.json")


def shard(source_root, manifest_path=MANIFEST, package=PACKAGE):
    if package.exists():
        raise FileExistsError(package)
    manifest_file = local_path(source_root, manifest_path)
    data_directory = manifest_path.parent
    manifest = json.loads(manifest_file.read_bytes())
    audit = json.loads(local_path(source_root, data_directory / "audit.json").read_bytes())
    train = manifest["split"]["files"]["train"]
    if (audit["manifest_sha256"] != digest(manifest_file) or not audit["cpu_backward"]
            or audit["splits"]["train"]["targets"] != train["expected_targets_with_eos"]):
        raise ValueError("Missing verification for the selected manifest")
    for record in [manifest["tokenizer"], *manifest["split"]["files"].values()]:
        if digest(local_path(source_root, record["file"])) != record["sha256"]:
            raise ValueError(f"Source file differs: {record['file']}")
    paths = [data_directory / relative for relative in (
        "manifest.json", "stats.json", "audit.json", "tokenizer.json", "extension-samples.jsonl",
        "splits/train.jsonl", "splits/val.jsonl", "splits/test.jsonl")]
    paths += [Path("artifacts/diverse-vi-sources") / relative for relative in (
        "vie_sentences_detailed.tsv.bz2", "literature-review.jsonl")]
    package.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=package.parent) as temporary:
        stage = Path(temporary) / "shards"
        stage.mkdir()
        for relative in paths:
            path = local_path(source_root, relative)
            parts = []
            with path.open("rb") as stream:
                index = 0
                while chunk := stream.read(CHUNK_BYTES):
                    name = f"{len(records):02d}-{index:03d}-{path.name}.gz"
                    destination = stage / name
                    destination.write_bytes(gzip.compress(chunk, compresslevel=6, mtime=0))
                    if destination.stat().st_size >= 45 * 1024 * 1024:
                        raise ValueError("Compressed part exceeds 45 MiB")
                    parts.append(dict(file=name, sha256=digest(destination)))
                    index += 1
            records.append(dict(target=relative.as_posix(), bytes=path.stat().st_size,
                                sha256=digest(path), parts=parts))
        payload = dict(schema=1, manifest=manifest_path.as_posix(),
                       targets=train["expected_targets_with_eos"], files=records)
        (stage / "distribution.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(package)
    print("SHARDED", package, sum(p.stat().st_size for p in package.iterdir()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--package", type=Path, default=PACKAGE)
    args = parser.parse_args()
    shard(args.source_root, args.manifest, args.package)

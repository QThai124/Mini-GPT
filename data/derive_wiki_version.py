"""Derive a new dataset version from a locked manifest by changing only its train split.

Two changes are offered, and the new manifest records both:

* ``--eval DIR`` removes from train every paragraph holding a source sentence
  of an evaluation set, by the rules of ``data.eval_decontam``; the rest of
  the article is kept. An article left without text is dropped.
* ``--popularity FILE --repeat K --repeat-share S`` ranks the train articles by
  popularity (descending, ties broken by the SHA-256 of the id) and takes the
  shortest prefix whose UTF-8 text reaches the share S of the train text.
  Ambiguous or unmentioned titles are never taken. Each article of the prefix
  is written K times in all, its copies next to each other; the trainer
  shuffles windows, so their position does not matter.

The validation and test files and the tokenizer are copied byte for byte. The
base version is only read; every output is a new file.

  python -m data.derive_wiki_version --base outputs/v4-wiki-r2/manifest-256.json \\
      --eval configs/wiki-eval-v2-test --output outputs/v4-wiki-r3
  python -m data.derive_wiki_version --base outputs/v4-wiki-r2/manifest-256.json \\
      --eval configs/wiki-eval-v2-test --popularity runs/popularity-train.jsonl \\
      --repeat 3 --repeat-share 0.2 --output outputs/v4-wiki-r3-pop
"""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys

from data.eval_decontam import EVAL_FILES, Matcher, clean_article, load_eval
from data.vi_tokenizer import encode_document, load_text_tokenizer

FIELDS = ("id", "url", "title", "text")
_STATE = {}


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _init(state):
    _STATE.clear()
    _STATE.update(state)
    if "tokenizer_path" in state:
        _STATE["tokenizer"] = load_text_tokenizer(state["tokenizer_path"], expected_sha256=state["tokenizer_sha256"])


def mapped(function, items, workers, state):
    """``function`` over ``items`` in order, in forked worker processes when ``workers`` > 1."""
    if workers <= 1:
        _init(state)
        yield from map(function, items)
        return
    with get_context("fork").Pool(workers, initializer=_init, initargs=(state,)) as pool:
        yield from pool.imap(function, items, chunksize=64)


def _clean(line):
    article = json.loads(line)
    if _STATE.get("matcher") is None:
        return article, None
    return clean_article(article, _STATE["matcher"], {}, False)


def _count(text):
    return len(encode_document(_STATE["tokenizer"], text, _STATE["special"])) - 1


def id_order(article_id):
    return hashlib.sha256(str(article_id).encode()).hexdigest()


def choose_repeated(rows, popularity, share):
    """Ids of the most popular articles whose text first reaches ``share`` of all train text."""
    missing = [r["id"] for r in rows if r["id"] not in popularity]
    if missing:
        raise ValueError(f"{len(missing)} train articles have no popularity score")
    sizes = {r["id"]: len(r["text"].encode("utf-8")) for r in rows}
    budget = share * sum(sizes.values())
    ranked = sorted(
        (r["id"] for r in rows if not popularity[r["id"]]["ambiguous"] and popularity[r["id"]]["popularity"] > 0),
        key=lambda i: (-popularity[i]["popularity"], id_order(i)),
    )
    chosen, total = [], 0
    for article_id in ranked:
        if total >= budget:
            break
        chosen.append(article_id)
        total += sizes[article_id]
    return chosen


def derive(
    base_path,
    output,
    *,
    root=Path("."),
    eval_dir=None,
    popularity_path=None,
    repeat=1,
    repeat_share=0.0,
    workers=1,
    version=None,
):
    root, output = Path(root), Path(output)
    if (root / output).exists():
        raise FileExistsError(f"Refusing to overwrite {root / output}")
    if repeat < 1 or (repeat > 1) != (popularity_path is not None) or (repeat > 1) != (repeat_share > 0):
        raise ValueError("--repeat above 1 needs both --popularity and a positive --repeat-share")
    if not 0 <= repeat_share <= 1:
        raise ValueError("--repeat-share must be within [0, 1]")
    base = json.loads((root / base_path).read_text(encoding="utf-8"))
    files = base["split"]["files"]
    token_config = base["tokenizer"]
    tokenizer_source = root / token_config["file"]
    for name, record in files.items():
        if file_hash(root / record["file"]) != record["sha256"]:
            raise ValueError(f"Split {name} does not match the base manifest")

    matcher, eval_hashes = None, None
    if eval_dir is not None:
        sentences, _ = load_eval(eval_dir)
        matcher = Matcher(sentences)
        eval_hashes = {name: file_hash(Path(eval_dir) / name) for name in EVAL_FILES}
    state = {"matcher": matcher}
    rows, records = [], []
    with open(root / files["train"]["file"], encoding="utf-8") as stream:
        lines = (line for line in stream if line.strip())
        for cleaned, record in mapped(_clean, lines, workers, state):
            if record is not None:
                records.append(record)
            if cleaned is not None:
                rows.append({k: cleaned[k] for k in FIELDS})

    repeated, popularity_hash = [], None
    if repeat > 1:
        popularity = {}
        with open(popularity_path, encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    popularity[str(row["id"])] = row
        popularity_hash = file_hash(popularity_path)
        repeated = choose_repeated(rows, popularity, repeat_share)
    copies = dict.fromkeys(repeated, repeat)

    (root / output / "splits").mkdir(parents=True)
    (root / output / "tokenizer").mkdir()
    tokenizer_path = output / "tokenizer" / Path(token_config["file"]).name
    shutil.copyfile(tokenizer_source, root / tokenizer_path)
    if file_hash(root / tokenizer_path) != token_config["sha256"]:
        raise ValueError("Tokenizer copy differs from the base manifest")
    state = {
        "tokenizer_path": str(root / tokenizer_path),
        "tokenizer_sha256": token_config["sha256"],
        "special": token_config["special_token_ids"],
    }
    targets = list(mapped(_count, (r["text"] for r in rows), workers, state))
    train_path = output / "splits" / "train.jsonl"
    with open(root / train_path, "x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            stream.write(line * copies.get(row["id"], 1))
    new_files = {
        "train": {
            "file": train_path.as_posix(),
            "sha256": file_hash(root / train_path),
            "articles": sum(copies.get(r["id"], 1) for r in rows),
            "unique_articles": len(rows),
            "text_bytes_utf8": sum(len(r["text"].encode("utf-8")) * copies.get(r["id"], 1) for r in rows),
            "expected_targets_with_eos": sum(t * copies.get(r["id"], 1) for r, t in zip(rows, targets)),
            "origin": files["train"]["file"],
        }
    }
    for name, record in files.items():
        if name == "train":
            continue
        target = output / "splits" / Path(record["file"]).name
        shutil.copyfile(root / record["file"], root / target)
        if file_hash(root / target) != record["sha256"]:
            raise ValueError(f"Copy of {name} differs from the base manifest")
        new_files[name] = {**record, "file": target.as_posix(), "origin": record["file"]}

    by_id = {r["id"]: (r, t) for r, t in zip(rows, targets)}
    with open(root / output / "repeated.jsonl", "x", encoding="utf-8", newline="\n") as stream:
        for rank, article_id in enumerate(repeated, 1):
            row, count = by_id[article_id]
            stream.write(
                json.dumps(
                    {
                        "rank": rank,
                        "id": article_id,
                        "title": row["title"],
                        "popularity": popularity[article_id]["popularity"],
                        "copies": repeat,
                        "text_bytes_utf8": len(row["text"].encode("utf-8")),
                        "targets": count,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    base_bytes = sum(len(r["text"].encode("utf-8")) for r in rows)
    repeated_bytes = sum(len(by_id[i][0]["text"].encode("utf-8")) for i in repeated)
    changes = {
        "eval_decontamination": (
            None
            if eval_dir is None
            else {
                "eval": str(eval_dir),
                "eval_sha256": eval_hashes,
                "rule": "paragraphs holding an evaluation source sentence removed (data.eval_decontam); "
                "the rest of the article kept",
            }
        ),
        "repeat": (
            None
            if repeat == 1
            else {
                "popularity": str(popularity_path),
                "popularity_sha256": popularity_hash,
                "copies": repeat,
                "share": repeat_share,
                "rule": "popularity descending, ties by SHA-256 of the id, ambiguous or zero popularity skipped; "
                "shortest prefix reaching the share of train UTF-8 text",
                "articles": len(repeated),
                "text_share": repeated_bytes / base_bytes if base_bytes else 0.0,
                "lowest_popularity": popularity[repeated[-1]]["popularity"] if repeated else None,
            }
        ),
    }
    audit = {
        "base": {
            "manifest": str(base_path),
            "sha256": file_hash(root / base_path),
            "train_articles": files["train"]["articles"],
        },
        "changes": changes,
        "decontamination": {
            "articles_changed": sum(r["reason"] == "eval_sentence" for r in records),
            "articles_removed": sum(r["reason"] == "eval_sentence_only" for r in records),
            "paragraphs_removed": sum(len(r.get("paragraphs", [])) for r in records),
            "eval_items_matched": len({i for r in records for p in r.get("paragraphs", []) for i in p["items"]}),
            "records": records,
        },
        "train": {k: v for k, v in new_files["train"].items() if k != "file"},
    }
    with open(root / output / "derivation.json", "x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(audit, ensure_ascii=False, indent=1) + "\n")
    context = base["batch_contract"]["context_length"]
    manifest = {
        "version": version or f"{output.name}-c{context}",
        "source": base["source"],
        "selection": {"derived_from": audit["base"], "changes": changes, "base_selection": base["selection"]},
        "split": {**base["split"], "files": new_files, "audit": "derivation.json", "selection": "repeated.jsonl"},
        "tokenizer": {**token_config, "file": tokenizer_path.as_posix()},
        "batch_contract": base["batch_contract"],
    }
    manifest_path = root / output / f"manifest-{context}.json"
    with open(manifest_path, "x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {
        "manifest": (output / manifest_path.name).as_posix(),
        "manifest_sha256": file_hash(manifest_path),
        "train": audit["train"],
        "changes": changes,
        "decontamination": {k: v for k, v in audit["decontamination"].items() if k != "records"},
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="Locked manifest, relative to --root")
    parser.add_argument("--output", type=Path, required=True, help="New version directory, relative to --root")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--eval", type=Path, help="Evaluation set whose source sentences leave train")
    parser.add_argument("--popularity", type=Path, help="JSONL of id, popularity and ambiguous for every train article")
    parser.add_argument("--repeat", type=int, default=1, help="Copies in all of each chosen article")
    parser.add_argument("--repeat-share", type=float, default=0.0, help="Share of train text to repeat")
    parser.add_argument("--version", help="Manifest version name")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        summary = derive(
            args.base,
            args.output,
            root=args.root,
            eval_dir=args.eval,
            popularity_path=args.popularity,
            repeat=args.repeat,
            repeat_share=args.repeat_share,
            workers=args.workers,
            version=args.version,
        )
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("DATASET_READY", flush=True)


if __name__ == "__main__":
    main()

"""Prompts that lead away from the opening passage, from later paragraphs of unseen articles.

    build_offprobe.py --index INDEX --data PASSAGE_SET --tokenizer-manifest MANIFEST --train-split FILE
                      [--exclude-ids FILE ...] [--exclude-split FILE ...] --articles N --output DIR [--seed 0]

Run from the source root with the source root and this folder on PYTHONPATH. The articles are outside the
training split, outside every file given as an exclusion (evaluation sets, held-out splits) and outside the
passage set's holdout ids, so no model saw their text and no training example was built from them: first the
articles of the passage set's val split, then others in a seeded order, N in all. For each one, the paragraphs
after the opening are read from the reference index. A sentence there that starts with the article's name
gives one prompt: the name and the first one to three words after it. A prompt is kept when
  - the app's own lookup (inference.grounding) finds this article for it, and
  - no sentence of the passage the app would show starts with the prompt, so the passage holds no ready
    continuation of these words.
At most two prompts per article. The rest of the source sentence is kept for reading; nothing is trained on
this file. It is a probe for the join between a prompt and what a model writes after it (junction.py).
"""
import argparse
import json
import random
import sqlite3
from pathlib import Path

from data.vi_tokenizer import load_text_tokenizer
from inference.defaults import app_settings
from inference.grounding import Grounding, generation_budget, strip_parentheses
from train.common import file_hash, read_json, write_json

from build_passage_v2 import DISAMBIGUATION, _BRACKET, base_name, excluded_ids, is_closed, openings, sentences, split_ids

PER_ARTICLE = 2
LATER_PASSAGES = 8
MIN_REST_WORDS = 4


def later_passages(connection, article_id):
    row = connection.execute("SELECT first_passage FROM articles WHERE article_id = ?", (article_id,)).fetchone()
    if row is None:
        return []
    first = row[0]
    found = connection.execute("SELECT article_id, body FROM passages WHERE rowid > ? AND rowid <= ? ORDER BY rowid",
                               (first, first + LATER_PASSAGES)).fetchall()
    bodies = []
    for owner, body in found:
        if owner != article_id:
            break
        bodies.append(body)
    return bodies


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer-manifest", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--exclude-ids", type=Path, nargs="*", default=[])
    parser.add_argument("--exclude-split", type=Path, nargs="*", default=[])
    parser.add_argument("--articles", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    manifest = read_json(args.data / "manifest.json")
    if file_hash(args.data / "val.jsonl") != manifest["split"]["files"]["val"]["sha256"]:
        raise ValueError("val.jsonl differs from its manifest")
    val = {}
    for line in (args.data / "val.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            val.setdefault(row["article_id"], row["title"])
    holdout = set(read_json(args.data / "holdout-ids.json")["article_ids"])
    excluded = excluded_ids(args.exclude_ids, args.exclude_split)
    blocked = (set().union(*excluded.values()) if excluded else set()) | split_ids(args.train_split) | holdout
    if blocked & set(val):
        raise ValueError("A val article is in the training split, an exclusion or the holdout ids")
    others = sorted((r[0], r[1]) for r in openings(args.index)
                    if r[0] not in blocked and r[0] not in val and not r[1].endswith(DISAMBIGUATION))
    rng = random.Random(args.seed)
    rng.shuffle(others)
    articles = (sorted(val.items()) + others)[:args.articles]
    spec = read_json(args.tokenizer_manifest)["tokenizer"]
    tokenizer = load_text_tokenizer(spec["file"], expected_sha256=spec["sha256"])
    settings = app_settings(read_json(args.tokenizer_manifest)["batch_contract"]["context_length"])
    grounding = Grounding(args.index, clean=False)
    grounding.prepare()
    connection = sqlite3.connect(f"file:{args.index / 'knowledge.sqlite'}?mode=ro", uri=True)
    rows, counts = [], {"articles": len(articles), "val_articles": min(len(val), args.articles),
                        "with_later_paragraphs": 0, "sentences_with_name": 0, "not_looked_up": 0,
                        "passage_continues_prompt": 0, "kept": 0, "articles_kept": 0}
    for article_id, title in articles:
        name = base_name(title)
        bodies = later_passages(connection, article_id)
        counts["with_later_paragraphs"] += bool(bodies)
        kept, firsts = [], set()
        for body in bodies:
            for sentence in sentences(body):
                sentence = strip_parentheses(sentence)
                if not sentence.startswith(name + " ") or not is_closed(sentence) or _BRACKET.search(sentence):
                    continue
                words = sentence[len(name) + 1:].split()
                if len(words) < MIN_REST_WORDS + 1 or not (words[0][0].isalpha() and words[0][0].islower()):
                    continue
                counts["sentences_with_name"] += 1
                take = rng.randint(1, min(3, len(words) - MIN_REST_WORDS))
                prompt = f"{name} {' '.join(words[:take])}"
                if words[0] in firsts:
                    continue
                context, source = grounding.context(prompt, tokenizer, generation_budget(tokenizer, prompt, settings))
                if source is None or source["article_id"] != article_id:
                    counts["not_looked_up"] += 1
                    continue
                if any(strip_parentheses(part).startswith(prompt + " ") for part in sentences(source["passage"])):
                    counts["passage_continues_prompt"] += 1
                    continue
                firsts.add(words[0])
                kept.append({"prompt": prompt, "reference": " " + " ".join(words[take:])})
        rng.shuffle(kept)
        for number, item in enumerate(kept[:PER_ARTICLE]):
            rows.append({"id": f"{article_id}-{number}", "split": "probe", "group": "free", "kind": None,
                         "article_id": article_id, "title": title, **item})
        counts["articles_kept"] += bool(kept)
    connection.close()
    counts["kept"] = len(rows)
    args.output.mkdir(parents=True)
    path = args.output / "prompts.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.output / "manifest.json", {
        "schema": "offpassage-probe-v1", "prompts": path.name, "prompts_sha256": file_hash(path),
        "passage_set_val_sha256": manifest["split"]["files"]["val"]["sha256"],
        "train_split_sha256": file_hash(args.train_split),
        "exclusions": {Path(p).as_posix(): len(ids) for p, ids in excluded.items()},
        "index_sha256": grounding.info["index_sha256"], "tokenizer_sha256": spec["sha256"], "seed": args.seed,
        "per_article": PER_ARTICLE, "counts": counts, "builder_sha256": file_hash(__file__)})
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()

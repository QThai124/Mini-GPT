"""Examples whose prompt leads away from the opening passage, added to a passage-following set.

    build_elsewhere.py build --index INDEX --data PASSAGE_SET --probe PROBE_DIR --output NEW_SET
                             [--exclude-ids FILE ...] [--exclude-split FILE ...]
                             [--per-article 2] [--later-passages 8] [--seed 0]
    build_elsewhere.py preview (the same arguments without --output) [--sample 5000] [--show 30]

Run from the source root with the source root and this folder on PYTHONPATH. In every example of PASSAGE_SET
(build_passage_v2.py) the passage holds the response, so a model trained on them alone can learn to paste a
sentence of the passage after any prompt. The examples written here have the same layout and a prompt that the
passage does not continue. For an article of the training split, a sentence of a later paragraph that starts
with the article's name gives the prompt (the name and the first one to three words after it) and the response
(the rest of that sentence without parenthesized asides, whole; a sentence the app could not write to its end
is left out, since nothing in the passage says where it could be cut). The response is the article's own
text, which is training text already; it is not in the passage. An example is kept when
  - the app's own lookup (inference.grounding) finds this article for the prompt;
  - the prompt is not "<name> là", which asks for the definition;
  - nothing the passage supports continues the prompt: no sentence of the passage starts with it, the
    definition read as "<name> là …" does not start with it, and no example of PASSAGE_SET for the same article
    starts with it;
  - the response is not in the passage: its words are not words of one sentence there in order, and its
    text is not written out there (a date inside a parenthesis, for one);
  - the response fits the app's limit and the whole sequence fits the model context.
At most PER_ARTICLE examples per article, with different first words. This is the construction of
build_offprobe.py, whose articles are outside the training split; no article of the probe, of the val split,
of the holdout ids or of an exclusion is used.

NEW_SET holds train.jsonl (the examples of PASSAGE_SET followed by the new ones, kind "elsewhere"), the val
split and the holdout ids of PASSAGE_SET unchanged, a manifest in the same form (build_passage_v2.py audit
reads it) and elsewhere.json with the counts and checks of the new examples.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import sqlite3

from data.vi_tokenizer import load_text_tokenizer
from inference.defaults import app_settings
from inference.grounding import Grounding, generation_budget, strip_parentheses
from train.common import file_hash, read_json, write_json

from build_passage_v2 import (CONTEXT_LENGTH, DISAMBIGUATION, MIN_RESPONSE_WORDS, _BRACKET, _WORD, base_name, closed,
                              definition_rest, ends_in_abbreviation, excluded_ids, is_closed, openings, sentences,
                              split_ids, split_words, supported)

KIND = "elsewhere"
MIN_REST_WORDS = 4  # as build_offprobe.py: words of the source sentence left after the prompt's words


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def later_passages(connection, article_id, limit):
    row = connection.execute("SELECT first_passage FROM articles WHERE article_id = ?", (article_id,)).fetchone()
    if row is None:
        return []
    found = connection.execute("SELECT article_id, body FROM passages WHERE rowid > ? AND rowid <= ? ORDER BY rowid",
                               (row[0], row[0] + limit)).fetchall()
    bodies = []
    for owner, body in found:
        if owner != article_id:
            break
        bodies.append(body)
    return bodies


class Builder:
    def __init__(self, args):
        self.args = args
        self.manifest = read_json(args.data / "manifest.json")
        for split in ("train", "val"):
            if file_hash(args.data / f"{split}.jsonl") != self.manifest["split"]["files"][split]["sha256"]:
                raise ValueError(f"{split}.jsonl differs from its manifest")
        self.base_rows = read_rows(args.data / "train.jsonl")
        self.known = {}
        for row in self.base_rows:
            self.known.setdefault(row["article_id"], []).append(row["prompt"] + row["response"])
        val_ids = {row["article_id"] for row in read_rows(args.data / "val.jsonl")}
        holdout = set(read_json(args.data / "holdout-ids.json")["article_ids"])
        probe = read_json(args.probe / "manifest.json")
        if file_hash(args.probe / probe["prompts"]) != probe["prompts_sha256"]:
            raise ValueError("The probe's prompts differ from its manifest")
        self.probe_sha256 = probe["prompts_sha256"]
        self.probe_ids = {row["article_id"] for row in read_rows(args.probe / probe["prompts"])}
        self.excluded = excluded_ids(args.exclude_ids, args.exclude_split)
        self.blocked = (set().union(*self.excluded.values()) if self.excluded else set()) | val_ids | holdout | self.probe_ids
        self.train_ids = split_ids(self.manifest["source"]["train_split"])
        if file_hash(self.manifest["source"]["train_split"]) != self.manifest["source"]["train_split_sha256"]:
            raise ValueError("The training split differs from the one the passage set was built from")
        if self.probe_ids & self.train_ids:
            raise ValueError("A probe article is in the training split")
        spec = self.manifest["tokenizer"]
        self.tokenizer = load_text_tokenizer(spec["file"], expected_sha256=spec["sha256"])
        self.settings = app_settings(CONTEXT_LENGTH)
        self.grounding = Grounding(args.index, clean=False)
        if self.grounding.info["index_sha256"] != self.manifest["source"]["database_sha256"]:
            raise ValueError("The reference index is not the one the passage set was built from")
        self.grounding.prepare()
        self.connection = sqlite3.connect(f"file:{args.index / 'knowledge.sqlite'}?mode=ro", uri=True)
        self.counts = {key: 0 for key in (
            "articles", "with_later_paragraphs", "sentences_with_name", "prompt_unusable", "bare_definition_prompt",
            "not_looked_up", "passage_continues_prompt", "definition_continues_prompt", "example_continues_prompt",
            "response_too_long", "response_unusable", "response_in_passage", "sequence_too_long", "candidates",
            "kept", "articles_kept")}

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def articles(self):
        return [(r[0], r[1]) for r in openings(self.args.index)
                if r[0] in self.train_ids and r[0] not in self.blocked and not r[1].endswith(DISAMBIGUATION)]

    def examples_for(self, article_id, title):
        counts, name = self.counts, base_name(title)
        rng = random.Random(f"{self.args.seed}:{KIND}:{article_id}")
        bodies = later_passages(self.connection, article_id, self.args.later_passages)
        counts["articles"] += 1
        counts["with_later_paragraphs"] += bool(bodies)
        kept, firsts = [], set()
        for body in bodies:
            for sentence in sentences(body):
                sentence = strip_parentheses(sentence)
                if not sentence.startswith(name + " ") or not is_closed(sentence) or _BRACKET.search(sentence):
                    continue
                text = sentence[len(name) + 1:]
                words = text.split()
                if len(words) < MIN_REST_WORDS + 1 or not (words[0][0].isalpha() and words[0][0].islower()):
                    continue
                counts["sentences_with_name"] += 1
                cut = split_words(text, rng.randint(1, 3))
                if words[0] in firsts:
                    continue
                if not cut:
                    counts["prompt_unusable"] += 1
                    continue
                prompt = f"{name} {cut[0]}"
                if prompt == f"{name} là":
                    counts["bare_definition_prompt"] += 1
                    continue
                context, source = self.grounding.context(
                    prompt, self.tokenizer, generation_budget(self.tokenizer, prompt, self.settings))
                if source is None or source["article_id"] != article_id:
                    counts["not_looked_up"] += 1
                    continue
                parts = [strip_parentheses(part) for part in sentences(source["passage"])]
                if any(part.startswith(prompt + " ") for part in parts):
                    counts["passage_continues_prompt"] += 1
                    continue
                rest = definition_rest(name, sentences(source["passage"])[0])[1]
                if rest is not None and f"{name} là{rest}".startswith(prompt + " "):
                    counts["definition_continues_prompt"] += 1
                    continue
                if any(text_.startswith(prompt + " ") for text_ in self.known.get(article_id, ())):
                    counts["example_continues_prompt"] += 1
                    continue
                response = closed(cut[1])
                if self.count(response) + 1 > self.settings.max_new_tokens:
                    counts["response_too_long"] += 1
                    continue
                if (len(_WORD.findall(response)) < MIN_RESPONSE_WORDS or ends_in_abbreviation(response)
                        or _BRACKET.search(prompt + response)):
                    counts["response_unusable"] += 1
                    continue
                if any(supported(response, part) for part in parts) or response.strip().rstrip(".") in context:
                    counts["response_in_passage"] += 1
                    continue
                if 1 + self.count(context) + self.count(prompt) + self.count(response) + 1 > CONTEXT_LENGTH:
                    counts["sequence_too_long"] += 1
                    continue
                firsts.add(words[0])
                kept.append({"context": context, "prompt": prompt, "response": response})
        counts["candidates"] += len(kept)
        rng.shuffle(kept)
        rows = [{"id": f"{article_id}-{KIND}-{number}", "article_id": article_id, "title": title, "kind": KIND, **item}
                for number, item in enumerate(kept[:self.args.per_article])]
        counts["kept"] += len(rows)
        counts["articles_kept"] += bool(rows)
        return rows


def preview(args):
    builder = Builder(args)
    articles = builder.articles()
    random.Random(args.seed).shuffle(articles)
    rows = []
    for article_id, title in articles[:args.sample]:
        rows += builder.examples_for(article_id, title)
    for row in rows[:args.show]:
        print("=" * 100)
        print("PASSAGE:", row["context"].strip()[:500])
        print(f"  [{row['kind']}] {row['prompt']} ||{row['response']}")
    first = {}
    for row in rows:
        word = row["prompt"][len(base_name(row["title"])) + 1:].split()[0]
        first[word] = first.get(word, 0) + 1
    lengths = [builder.count(row["response"]) + 1 for row in rows]
    print(json.dumps({"train_articles": len(articles), "counts": builder.counts,
                      "first_words": dict(sorted(first.items(), key=lambda item: -item[1])[:15]),
                      "response_tokens_mean": sum(lengths) / max(1, len(lengths))}, ensure_ascii=False))


def build(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    builder = Builder(args)
    new_rows = []
    for article_id, title in builder.articles():
        new_rows += builder.examples_for(article_id, title)
    manifest, count = builder.manifest, builder.count
    rows = builder.base_rows + new_rows
    args.output.mkdir(parents=True)
    path = args.output / "train.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name in ("val.jsonl", "holdout-ids.json"):
        shutil.copyfile(args.data / name, args.output / name)
    kinds = {}
    for row in rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    base = manifest["split"]["files"]["train"]
    new_targets = sum(count(row["response"]) + 1 for row in new_rows)
    files = {
        "train": {"file": path.as_posix(), "sha256": file_hash(path), "examples": len(rows),
                  "articles": len({row["article_id"] for row in rows}), "kinds": dict(sorted(kinds.items())),
                  "expected_targets_with_eos": base["expected_targets_with_eos"] + new_targets},
        "val": {**manifest["split"]["files"]["val"], "file": (args.output / "val.jsonl").as_posix()},
    }
    if file_hash(args.output / "val.jsonl") != files["val"]["sha256"]:
        raise ValueError("The copied val split differs")
    new_ids = {row["article_id"] for row in new_rows}
    blocked = set().union(*builder.excluded.values()) if builder.excluded else set()
    report = {
        "schema": "passage-set-elsewhere-v1", "kind": KIND, "examples": len(new_rows), "articles": len(new_ids),
        "targets_with_eos": new_targets, "per_article": args.per_article, "later_passages": args.later_passages,
        "seed": args.seed, "counts": builder.counts,
        "base_set": args.data.as_posix(), "base_train_sha256": base["sha256"], "base_examples": base["examples"],
        "probe_prompts_sha256": builder.probe_sha256,
        "checks": {
            "articles_outside_train_split": len(new_ids - builder.train_ids),
            "articles_in_exclusions": len(new_ids & blocked),
            "articles_in_probe": len(new_ids & builder.probe_ids),
            "articles_in_exclusions_val_holdout_or_probe": len(new_ids & builder.blocked),
            "bare_definition_prompts": sum(row["prompt"] == base_name(row["title"]) + " là" for row in new_rows),
            "response_verbatim_in_passage": sum(row["response"].strip().rstrip(".") in row["context"] for row in new_rows),
            "prompt_of_another_example": sum(
                any(text.startswith(row["prompt"] + " ") for text in builder.known.get(row["article_id"], ()))
                for row in new_rows),
        },
        "articles_with_other_examples": len(new_ids & set(builder.known)),
        "response_tokens_mean": new_targets / max(1, len(new_rows)),
        "exclusions": {name: len(ids) for name, ids in builder.excluded.items()},
        "builder_sha256": file_hash(__file__),
    }
    report["ok"] = not any(report["checks"].values())
    write_json(args.output / "elsewhere.json", report)
    write_json(args.output / "manifest.json", {
        **manifest, "version": args.output.name, "split": {"files": files},
        "holdout": {**manifest["holdout"], "file": (args.output / "holdout-ids.json").as_posix()},
        "design": {**manifest["design"], "created": datetime.now(timezone.utc).isoformat(),
                   "kinds": [*manifest["design"]["kinds"], KIND],
                   "elsewhere": {"file": "elsewhere.json", "sha256": file_hash(args.output / "elsewhere.json"),
                                 "base_set": args.data.as_posix(), "base_manifest_sha256": file_hash(args.data / "manifest.json"),
                                 "base_builder_sha256": manifest["design"]["builder_sha256"],
                                 "builder_sha256": file_hash(__file__)}}})
    print(json.dumps({"train": files["train"], "elsewhere": {k: report[k] for k in ("examples", "articles", "counts",
                                                                                   "checks", "ok")}},
                     ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="task", required=True)
    for task in ("preview", "build"):
        p = sub.add_parser(task)
        p.add_argument("--index", type=Path, required=True)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--probe", type=Path, required=True)
        p.add_argument("--exclude-ids", type=Path, nargs="*", default=[])
        p.add_argument("--exclude-split", type=Path, nargs="*", default=[])
        p.add_argument("--per-article", type=int, default=2)
        p.add_argument("--later-passages", type=int, default=8)
        p.add_argument("--seed", type=int, default=0)
        if task == "build":
            p.add_argument("--output", type=Path, required=True)
        else:
            p.add_argument("--sample", type=int, default=5000)
            p.add_argument("--show", type=int, default=30)
    args = parser.parse_args()
    {"preview": preview, "build": build}[args.task](args)


if __name__ == "__main__":
    main()

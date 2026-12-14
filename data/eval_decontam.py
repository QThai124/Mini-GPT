"""Remove the sentences of a locked evaluation set from training articles.

Every item of the encyclopedic evaluation set (``configs/wiki-eval-v1``) copies
its fact from the first sentence of a Wikipedia article. Training text that
holds one of those sentences would let a model recall the answer word for word,
so each paragraph holding one is removed, dev and test alike. A sentence is
matched after NFC, case folding and whitespace collapsing, and also with
parenthetical groups removed on both sides, so a copy with other dates or
spellings in its brackets still matches. With ``--drop-source-articles`` the
articles the items were taken from are removed whole.

The input is only read; the output and the report are new files. Without
``--output`` the script only reports what it would remove.

  python -m data.eval_decontam --eval configs/wiki-eval-v1 --input train.jsonl --output clean.jsonl --report report.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

EVAL_FILES = ("cloze.jsonl", "prompts.jsonl")
MIN_KEY_CHARS = 40


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def without_parentheses(text):
    return re.sub(r"\([^()]*\)", " ", text)


def keys_of(sentence):
    """Normalized forms of a sentence; the bracket-free one only when it is still long enough to be specific."""
    keys = {normalize(sentence)}
    bare = normalize(without_parentheses(sentence))
    if len(bare) >= MIN_KEY_CHARS:
        keys.add(bare)
    return keys


def load_eval(directory):
    """Source sentences and source articles of every item, from all splits."""
    directory = Path(directory)
    sentences, articles = {}, {}
    for name in EVAL_FILES:
        for line in (directory / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            source = row["source"]
            sentences.setdefault(source["sentence"], []).append(row["id"])
            articles[str(source["article_id"])] = source["title"]
    return sentences, articles


class Matcher:
    def __init__(self, sentences):
        self.keys = {}
        for sentence, ids in sentences.items():
            for key in keys_of(sentence):
                self.keys.setdefault(key, set()).update(ids)

    def __call__(self, paragraph):
        """Evaluation item ids whose source sentence occurs in ``paragraph``."""
        plain = normalize(paragraph)
        bare = normalize(without_parentheses(paragraph))
        found = set()
        for key, ids in self.keys.items():
            if key in plain or key in bare:
                found |= ids
        return found


def clean_article(article, matcher, source_articles, drop_source_articles):
    """(article or None, removal record or None). Paragraphs are separated by newlines."""
    article_id = str(article.get("id"))
    if drop_source_articles and article_id in source_articles:
        return None, {"id": article_id, "title": article.get("title"), "reason": "source_article"}
    kept, removed = [], []
    for number, paragraph in enumerate(article["text"].split("\n")):
        items = matcher(paragraph) if paragraph.strip() else set()
        if items:
            removed.append({"paragraph": number, "chars": len(paragraph), "items": sorted(items)})
        else:
            kept.append(paragraph)
    if not removed:
        return article, None
    record = {"id": article_id, "title": article.get("title"), "reason": "eval_sentence", "paragraphs": removed}
    text = "\n".join(kept).strip("\n")
    if not text.strip():
        record["reason"] = "eval_sentence_only"
        return None, record
    return {**article, "text": text}, record


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(eval_dir, input_path, output_path, *, drop_source_articles=False):
    sentences, source_articles = load_eval(eval_dir)
    matcher = Matcher(sentences)
    records, articles, kept, chars_in, chars_out = [], 0, 0, 0, 0
    out = open(output_path, "x", encoding="utf-8", newline="\n") if output_path else None
    try:
        with open(input_path, encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                article = json.loads(line)
                articles += 1
                chars_in += len(article["text"])
                cleaned, record = clean_article(article, matcher, source_articles, drop_source_articles)
                if record:
                    records.append(record)
                if cleaned is not None:
                    kept += 1
                    chars_out += len(cleaned["text"])
                    if out:
                        out.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
    finally:
        if out:
            out.close()
    matched = sorted({item for r in records for p in r.get("paragraphs", []) for item in p["items"]})
    eval_dir = Path(eval_dir)
    report = {
        "eval_sha256": {name: file_hash(eval_dir / name) for name in EVAL_FILES},
        "input_sha256": file_hash(input_path),
        "output_sha256": file_hash(output_path) if output_path else None,
        "drop_source_articles": drop_source_articles,
        "eval_sentences": len(sentences),
        "articles_in": articles,
        "articles_out": kept,
        "chars_in": chars_in,
        "chars_out": chars_out,
        "articles_changed": sum(r["reason"] == "eval_sentence" for r in records),
        "articles_removed": {
            reason: sum(r["reason"] == reason for r in records) for reason in ("source_article", "eval_sentence_only")
        },
        "paragraphs_removed": sum(len(r.get("paragraphs", [])) for r in records),
        "eval_items_matched": len(matched),
        "records": records,
    }
    return report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval", type=Path, default=Path("configs/wiki-eval-v1"))
    parser.add_argument("--input", type=Path, required=True, help="JSONL articles with id, title, text")
    parser.add_argument("--output", type=Path, help="Cleaned JSONL; leave out to only report")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--drop-source-articles", action="store_true")
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path is not None and path.exists():
            parser.error(f"Refusing to overwrite {path}")
    if args.output is not None and args.output.resolve() == args.input.resolve():
        parser.error("Output must be a new file")
    report = run(args.eval, args.input, args.output, drop_source_articles=args.drop_source_articles)
    with open(args.report, "x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

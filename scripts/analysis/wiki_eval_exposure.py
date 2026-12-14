"""Exposure of an encyclopedic evaluation set to a training split.

For every cloze item and continuation prompt: whether the source article is in
the split (by article id), how many training articles mention the subject, how
many mention the subject and the gold answer, and how many hold the source
sentence verbatim. Text is compared after NFC normalisation, as in
``scripts.analysis.build_wiki_eval``. Only the standard library is used, so the script
can run where the training split is stored.

    python -I scripts/analysis/wiki_eval_exposure.py --set configs/wiki-eval-v2-test \
        --train outputs/v4-wiki-r2/splits/train.jsonl \
        --label outputs/v4-wiki-r2/splits/train.jsonl --out exposure-v4.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata


def nfc(text):
    return unicodedata.normalize("NFC", text)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def targets(cloze, prompts):
    """(section, id, article id, subject, answer or None, source sentence) for every row."""
    rows = [
        (
            "cloze",
            r["id"],
            str(r["source"]["article_id"]),
            nfc(r["subject"]),
            nfc(r["answer"].strip()),
            nfc(r["source"]["sentence"]),
        )
        for r in cloze
    ]
    rows += [
        (
            "prompts",
            r["id"],
            str(r["source"]["article_id"]),
            nfc(r["source"]["title"]),
            None,
            nfc(r["source"]["sentence"]),
        )
        for r in prompts
    ]
    return rows


def exposure(rows, train_path):
    counts = {
        (section, key): {
            "article_in_train": False,
            "subject_articles": 0,
            **({"subject_and_answer_articles": 0} if answer is not None else {}),
            "source_sentence": 0,
        }
        for section, key, _, _, answer, _ in rows
    }
    by_article = {}
    for section, key, article, *_ in rows:
        by_article.setdefault(article, []).append((section, key))
    articles = 0
    digest = hashlib.sha256()
    with open(train_path, "rb") as f:
        for raw in f:
            digest.update(raw)
            if not raw.strip():
                continue
            articles += 1
            record = json.loads(raw)
            for target in by_article.get(str(record["id"]), ()):
                counts[target]["article_in_train"] = True
            text = nfc(record["text"])
            for section, key, _, subject, answer, sentence in rows:
                if subject in text:
                    entry = counts[(section, key)]
                    entry["subject_articles"] += 1
                    if answer is not None:
                        entry["subject_and_answer_articles"] += answer in text
                    entry["source_sentence"] += sentence in text
    return counts, articles, digest.hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", type=Path, required=True, help="folder with cloze.jsonl and prompts.jsonl")
    parser.add_argument("--train", type=Path, required=True, help="training split, JSON lines with id and text")
    parser.add_argument("--label", required=True, help="name recorded for the training split")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")
    cloze_path, prompts_path = args.set / "cloze.jsonl", args.set / "prompts.jsonl"
    rows = targets(read_jsonl(cloze_path), read_jsonl(prompts_path))
    if len({(section, key) for section, key, *_ in rows}) != len(rows):
        raise SystemExit("Duplicate ids in the evaluation set")
    counts, articles, train_sha = exposure(rows, args.train)
    report = {
        "train": {"label": args.label, "sha256": train_sha, "articles": articles},
        "inputs_sha256": {"cloze.jsonl": sha256(cloze_path), "prompts.jsonl": sha256(prompts_path)},
    }
    for section in ("cloze", "prompts"):
        report[section] = {key: counts[(s, key)] for s, key, *_ in rows if s == section}
    # Rows, not articles: how many items have their source article / sentence in the split.
    report["rows_exposed"] = {
        section: {
            field: sum(bool(v[field]) for v in report[section].values())
            for field in ("article_in_train", "source_sentence")
        }
        for section in ("cloze", "prompts")
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Name lookup check for inference.grounding: does a typed subject find its Wikipedia article?

  build OUT          write the name sets
  build-confirm OUT  write the confirmation sets: subjects of wiki-eval-v4-test and new negatives
  run SETS OUT       run Grounding.source on every prompt of SETS

Entity prompts come from the subjects of the wiki-eval items, each typed three ways:
  exact       "<title> là"
  accentless  the title without diacritics, then "la"
  short       the last word of a person's name, "<word> là"
The expected article is the item's source article. "dev" holds the subjects of the dev split
of wiki-eval v1; "heldout" those of the test splits of wiki-eval v1, v2-test and v3-test, for a
check after the lookup rules are fixed on dev. Negative prompts have no subject to find: the
out-of-domain prompts of configs/prompt_check_prompts.json and everyday sentences whose subject
is a pronoun or a phrase such as "Mẹ tôi". Once "heldout" was spent, "confirm" takes the
subjects of wiki-eval-v4-test, with negatives written for it (EVERYDAY_CONFIRM).

Outcomes: correct (the expected article), wrong (another article), none (no article); for the
negatives, found or none. A short name that is itself the exact title of another article
("Dior" for Christian Dior) counts as wrong. Neither command overwrites an output.
"""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import inference.grounding
import inference.retrieval
from inference.grounding import DEFAULT_INDEX, Grounding
from train.common import file_hash, write_json

PERSON = {"nationality", "occupation", "birth_year", "person"}
EVERYDAY = [
    "Tôi là sinh viên năm hai",
    "Anh là người tốt",
    "Em là ai",
    "Chị là giáo viên",
    "Ông là người",
    "Bà là người",
    "Cô là",
    "Chú là",
    "Bác là",
    "Nó là con chó",
    "Họ là những người",
    "Chúng tôi là",
    "Chúng ta là",
    "Bạn là ai",
    "Mình là",
    "Anh ấy là",
    "Cô ấy là",
    "Ông ấy là",
    "Mẹ tôi là",
    "Bố tôi là",
    "Em tôi là",
    "Hôm nay là ngày",
    "Đây là",
    "Đó là",
    "Điều quan trọng là",
    "Vấn đề là",
    "Cuộc sống là",
    "Ngày mai là",
    "Ai là người",
    "Cái này là",
    "Toi la sinh vien",
    "Anh la nguoi tot",
    "Hom nay la ngay",
    "Me toi la",
]
# Written before the confirmation run; none of them names a Wikipedia subject.
EVERYDAY_CONFIRM = [
    "Bạn tôi là người",
    "Ông nội tôi là",
    "Bà ngoại tôi là",
    "Con tôi là học sinh",
    "Nhà tôi là",
    "Lớp tôi là",
    "Cậu ấy là ai",
    "Người ấy là",
    "Chị ấy là bác sĩ",
    "Bà ấy là",
    "Họ đều là",
    "Chúng mình là bạn",
    "Các em là",
    "Mọi người là",
    "Ai cũng là",
    "Đấy là lý do",
    "Kia là nhà tôi",
    "Này là",
    "Hôm qua là chủ nhật",
    "Sáng nay là",
    "Năm nay là",
    "Tuần sau là",
    "Bây giờ là mấy giờ",
    "Điều tôi muốn nói là",
    "Ước mơ của tôi là",
    "Lý do là",
    "Kết quả là",
    "Thật ra là",
    "Tóm lại là",
    "Câu trả lời là",
    "Ban toi la",
    "Ong noi toi la",
    "Nha toi la",
    "Cau ay la ai",
    "Hom qua la chu nhat",
    "Ly do la",
    "Ket qua la",
    "Chung minh la ban",
    "Nguoi ay la",
    "Em la hoc sinh",
    "Viết cho tôi một bài thơ về mùa thu",
    "Giá vàng hôm nay là",
    "Cách nấu phở là",
    "Làm sao để học giỏi",
    "Tôi nên mua điện thoại nào",
]
SOURCES = {
    "dev": [("configs/wiki-eval-v1/cloze.jsonl", "dev"), ("configs/wiki-eval-v1/prompts.jsonl", "dev")],
    "heldout": [
        ("configs/wiki-eval-v1/cloze.jsonl", "test"),
        ("configs/wiki-eval-v1/prompts.jsonl", "test"),
        ("configs/wiki-eval-v2-test/cloze.jsonl", "test"),
        ("configs/wiki-eval-v2-test/prompts.jsonl", "test"),
        ("configs/wiki-eval-v3-test/cloze.jsonl", "test"),
        ("configs/wiki-eval-v3-test/prompts.jsonl", "test"),
    ],
}
CONFIRM = {
    "confirm": [("configs/wiki-eval-v4-test/cloze.jsonl", "test"), ("configs/wiki-eval-v4-test/prompts.jsonl", "test")]
}
CODE = {"inference/grounding.py": inference.grounding, "inference/retrieval.py": inference.retrieval}


def ascii_fold(text):
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))


def subjects(path, split):
    found = {}
    for row in (json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()):
        if row["split"] != split:
            continue
        name = row.get("subject") or re.sub(r" là$", "", row["prompt"])
        kind = row.get("relation") or row.get("group")
        found.setdefault(
            name,
            {
                "subject": name,
                "article_id": row["source"]["article_id"],
                "title": row["source"]["title"],
                "person": kind in PERSON,
            },
        )
    return list(found.values())


def entity_rows(sources):
    rows = []
    for name, files in sources.items():
        seen = {}
        for path, split in files:
            for subject in subjects(path, split):
                seen.setdefault(subject["subject"], subject)
        for s in seen.values():
            rows.append({"set": name, "variant": "exact", "prompt": f"{s['subject']} là", **s})
            rows.append({"set": name, "variant": "accentless", "prompt": f"{ascii_fold(s['subject'])} la", **s})
            words = re.sub(r"\s*\([^)]*\)", "", s["subject"]).split()
            if s["person"] and len(words) >= 2:
                rows.append({"set": name, "variant": "short", "prompt": f"{words[-1]} là", **s})
    return rows


def build(out):
    rows = entity_rows(SOURCES)
    check = json.loads(Path("configs/prompt_check_prompts.json").read_text(encoding="utf-8"))
    rows += [
        {"set": "negative", "variant": "prompt_check_" + r["group"], "prompt": r["prompt"], "article_id": None}
        for r in check["out_of_domain"]
    ]
    rows += [{"set": "negative", "variant": "everyday", "prompt": p, "article_id": None} for p in EVERYDAY]
    write_json(out, rows)
    print(len(rows), "prompts")


def build_confirm(out):
    rows = entity_rows(CONFIRM)
    rows += [{"set": "negative", "variant": "everyday", "prompt": p, "article_id": None} for p in EVERYDAY_CONFIRM]
    write_json(out, rows)
    print(len(rows), "prompts")


def run(sets_path, out, index):
    rows = json.loads(Path(sets_path).read_text(encoding="utf-8"))
    grounding = Grounding(index)
    results, table = [], {}
    for row in rows:
        found = grounding.source(row["prompt"])
        got = found and found["article_id"]
        if row["article_id"] is None:
            outcome = "found" if got else "none"
        else:
            outcome = "none" if not got else ("correct" if got == row["article_id"] else "wrong")
        results.append(
            {
                "prompt": row["prompt"],
                "set": row["set"],
                "variant": row["variant"],
                "expected": row["article_id"],
                "expected_title": row.get("title"),
                "got": got,
                "title": found and found["title"],
                "match": found and found.get("match"),
                "outcome": outcome,
            }
        )
        key = f"{row['set']}/{row['variant'] if row['set'] != 'negative' else 'all'}"
        table.setdefault(key, {}).setdefault(outcome, 0)
        table[key][outcome] += 1
    sets_name = Path(sets_path).name if Path(sets_path).is_absolute() else Path(sets_path).as_posix()
    write_json(
        out,
        {
            "sets": sets_name,
            "sets_sha256": file_hash(sets_path),
            "index_sha256": grounding.info["index_sha256"],
            "code_sha256": {name: file_hash(module.__file__) for name, module in CODE.items()},
            "table": {key: table[key] for key in sorted(table)},
            "results": results,
        },
    )
    for key in sorted(table):
        print(key, table[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("output", type=Path)
    commands.add_parser("build-confirm").add_argument("output", type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("sets", type=Path)
    runner.add_argument("output", type=Path)
    runner.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="reference index folder")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    if args.command == "build":
        build(args.output)
    elif args.command == "build-confirm":
        build_confirm(args.output)
    elif not (args.index / "index.json").is_file():
        raise SystemExit(f"Reference index not found: {args.index}")
    else:
        run(args.sets, args.output, args.index)


if __name__ == "__main__":
    main()

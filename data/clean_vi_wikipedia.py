"""Clean the day-two Wikipedia subset and produce a before/after review."""

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

MIN_CHARS = 80
REVIEW_SEED = 42
REVIEW_COUNT = 30
CONTROL_CHARS = dict.fromkeys(
    [code for code in (*range(32), *range(127, 160)) if code not in (9, 10)] + [0x00AD, 0x200B, 0xFEFF]
)
REFERENCES = re.compile(r"<ref\b[^<>]*?/\s*>|<ref\b[^<>]*>(?:(?!<ref\b).)*?</ref\s*>", re.I | re.S)
TABLE_MARKER = re.compile(r"^[ \t]*(\{\||\|\})[^\n]*", re.M)
TEMPLATE = re.compile(r"\{\{([^{}|\n]+)\s*(?:\|([^{}]*))?\}\}")
METADATA_LINE = re.compile(r"^[ \t]*\[\[(?:Thể loại|Category|Tập tin|File|Image):[^\n]*$", re.M | re.I)
WIKI_LINK = re.compile(r"\[\[([^|\[\]\n]+)(?:\|([^\[\]\n]+))?\]\]")
RESIDUAL_WIKI = re.compile(r"\{\{|\[\[|\{\||<\s*/?ref\b", re.I)
HTML_TAG = re.compile(r"</?[a-zA-Z][\w:-]*(?:\s+[^<>]*)?\s*/?>")

CHANGE_NAMES = {
    "unicode": "NFC hoặc xuống dòng",
    "controls": "Ký tự điều khiển/vô hình",
    "reference": "Chú thích hoặc comment",
    "table": "Bảng wiki",
    "template_metadata": "Template thông tin/điều hướng",
    "template_text": "Template trích dẫn hoặc nowrap",
    "wiki_metadata": "Dòng danh mục/tệp ảnh hoặc dấu đóng rời",
    "link": "Liên kết wiki",
    "whitespace": "Khoảng trắng cuối dòng hoặc biên bài",
}


def remove_tables(text):
    spans = []
    stack = []
    for match in TABLE_MARKER.finditer(text):
        if match[1] == "{|":
            stack.append(match.start())
        elif stack:
            start = stack.pop()
            if not stack:
                spans.append((start, match.end()))
    for start, end in reversed(spans):
        text = text[:start] + text[end:]
    return text, len(spans)


def simplify_templates(text, changes):
    def replace(match):
        name = match[1].strip().casefold()
        if name in {"dablink", "bảng phân loại"} or name.startswith(("infobox ", "hộp thông tin ")):
            changes["template_metadata"] += 1
            return ""
        if name in {"cquote", "pull quote", "nowrap"} and match[2]:
            first_argument = match[2].split("|", 1)[0].strip()
            content = re.sub(r"^1\s*=\s*", "", first_argument)
            if content:
                changes["template_text"] += 1
                return content
        return match[0]

    revised = TEMPLATE.sub(replace, text)
    while revised != text:
        text = revised
        revised = TEMPLATE.sub(replace, text)
    return revised


def clean_text(raw, trace=None):
    changes = Counter()
    text = unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
    changes["unicode"] = int(text != raw)
    without_controls = text.translate(CONTROL_CHARS)
    changes["controls"] = len(text) - len(without_controls)
    without_refs, references = REFERENCES.subn("", without_controls)
    without_refs, comments = re.subn(r"<!--.*?-->", "", without_refs, flags=re.S)
    changes["reference"] = references + comments
    without_tables, changes["table"] = remove_tables(without_refs)
    without_templates = simplify_templates(without_tables, changes)
    without_metadata, metadata = METADATA_LINE.subn("", without_templates)
    without_metadata, detached = re.subn(r"^[ \t]*(?:\]\]|\|\})[ \t]*$", "", without_metadata, flags=re.M)
    changes["wiki_metadata"] = metadata + detached
    with_link_labels, changes["link"] = WIKI_LINK.subn(lambda match: match[2] or match[1], without_metadata)
    trimmed = re.sub(r"[ \t]+$", "", with_link_labels, flags=re.M).strip()
    changes["whitespace"] = int(trimmed != with_link_labels)
    if trace is not None:
        trace.update(
            {
                "Ký tự vô hình": (text, without_controls),
                "Chú thích": (without_controls, without_refs),
                "Bảng wiki": (without_refs, without_tables),
                "Template trích dẫn": (without_tables, without_templates),
                "Template thông tin": (without_tables, without_templates),
                "Dòng metadata wiki": (without_templates, without_metadata),
            }
        )
    return unicodedata.normalize("NFC", trimmed), changes


def choose_review(rows):
    targeted_checks = (
        ("Bài bị loại", lambda row: row["drop"] is not None),
        ("Chú thích", lambda row: row["changes"]["reference"] > 0),
        ("Bảng wiki", lambda row: row["changes"]["table"] > 0),
        ("Template trích dẫn", lambda row: row["changes"]["template_text"] > 0),
        ("Template thông tin", lambda row: row["changes"]["template_metadata"] > 0),
        ("Ký tự vô hình", lambda row: row["changes"]["controls"] > 0),
        ("Dòng metadata wiki", lambda row: row["changes"]["wiki_metadata"] > 0),
        ("Markup chưa hoàn chỉnh", lambda row: RESIDUAL_WIKI.search(row["cleaned"]) is not None),
        ("Ví dụ HTML/CSS", lambda row: row["article"]["title"] in {"XHTML", "CSS"}),
        ("Bài dài", lambda row: len(row["article"]["text"]) >= 100_000),
    )
    review = []
    used = set()
    for label, matches in targeted_checks:
        for row in rows:
            article_id = row["article"]["id"]
            if article_id not in used and matches(row):
                review.append((label, row))
                used.add(article_id)
                break
    remaining = sorted(
        (row for row in rows if row["article"]["id"] not in used),
        key=lambda row: hashlib.sha256(f"review:{REVIEW_SEED}:{row['article']['id']}".encode()).digest(),
    )
    review.extend(("Mẫu ngẫu nhiên theo hash", row) for row in remaining[: REVIEW_COUNT - len(review)])
    return review


def preview(text, offset):
    start = max(0, offset - 28)
    end = min(len(text), offset + 105)
    snippet = text[start:end].replace("\n", " ↵ ").replace("\t", " ⇥ ")
    snippet = snippet.replace("\u200b", "[U+200B]").replace("\u00ad", "[U+00AD]").replace("\ufeff", "[U+FEFF]")
    return ("…" if start else "") + html.escape(snippet).replace("|", "&#124;") + ("…" if end < len(text) else "")


def review_excerpt(label, row):
    raw = row["article"]["text"]
    cleaned = row["cleaned"]
    trace = {}
    clean_text(raw, trace)
    before, after = trace.get(label, (raw, cleaned))
    pattern = {"Markup chưa hoàn chỉnh": RESIDUAL_WIKI, "Ví dụ HTML/CSS": HTML_TAG}.get(label)
    if pattern is not None:
        before_match, after_match = pattern.search(before), pattern.search(after)
        if before_match is not None and after_match is not None:
            return preview(before, before_match.start()), preview(after, after_match.start())
    offset = (
        0
        if before == after
        else next(
            (i for i, (left, right) in enumerate(zip(before, after)) if left != right), min(len(before), len(after))
        )
    )
    return preview(before, offset), preview(after, offset)


def build_report(rows, review, input_bytes, output_bytes):
    kept = [row for row in rows if row["drop"] is None]
    dropped = Counter(row["drop"] for row in rows if row["drop"])
    residual = [row for row in kept if RESIDUAL_WIKI.search(row["cleaned"])]
    raw_under_100 = sum(len(row["article"]["text"].strip()) < 100 for row in rows)
    lines = [
        "# Làm sạch tập con Wikipedia tiếng Việt",
        "",
        f"- Số bài đầu vào **{len(rows):,}**. Giữ lại **{len(kept):,}**. Loại **{len(rows) - len(kept):,}**.",
        f"- Số byte trường `text` trước và sau lần lượt là **{sum(len(row['article']['text'].encode('utf-8')) for row in rows):,}** và **{sum(len(row['cleaned'].encode('utf-8')) for row in kept):,}**.",
        f"- Ngưỡng tối thiểu **{MIN_CHARS} ký tự** sau làm sạch. Trong dữ liệu thô có {raw_under_100:,} bài dưới 100 ký tự, gồm nhiều bài ngắn còn nội dung.",
        f"- Loại do rỗng sau làm sạch **{dropped['Rỗng']}**. Loại do còn dưới {MIN_CHARS} ký tự **{dropped['Quá ngắn']}**.",
        f"- SHA-256 đầu vào `{hashlib.sha256(input_bytes).hexdigest()}`. SHA-256 đầu ra `{hashlib.sha256(output_bytes).hexdigest()}`.",
        "",
        "Chuẩn hóa UTF-8, NFC và xuống dòng về LF. Bỏ một số ký tự vô hình đã gặp, chú thích `<ref>` có cấu trúc hoàn chỉnh, bảng wiki có đủ dấu mở/đóng và template metadata đã nhận diện. Giữ phần văn bản của trích dẫn và liên kết khi nhận diện được. Bảng wiki và dòng tệp ảnh/danh mục được loại khỏi corpus văn xuôi. Giữ hoa/thường, dấu tiếng Việt, dấu câu, số trong đoạn văn và ngắt đoạn. Giữ thẻ HTML trong ví dụ mã và ký hiệu khoa học. [Cú pháp bảng](https://www.mediawiki.org/wiki/Help:Tables), [cú pháp chú thích](https://www.mediawiki.org/wiki/Help:Cite).",
        "",
        "| Quy tắc | Số bài có thay đổi |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {label} | {sum(row['changes'][key] > 0 for row in rows):,} |" for key, label in CHANGE_NAMES.items()
    )
    lines.extend(
        [
            "",
            f"Sau làm sạch còn **{len(residual)} bài** có dấu hiệu wiki cần xem lại. Pipeline giữ các đoạn chưa xác định được ranh giới để tránh xóa văn xuôi. Còn {sum(HTML_TAG.search(row['cleaned']) is not None for row in kept)} bài chứa chuỗi giống thẻ HTML, gồm các ví dụ mã hoặc ký hiệu khoa học.",
            "",
            "| ID | Bài còn dấu hiệu wiki |",
            "|---|---|",
        ]
    )
    lines.extend(
        f"| {row['article']['id']} | [{row['article']['title']}]({row['article']['url']}) |" for row in residual
    )
    lines.extend(
        [
            "",
            "## Đối chiếu trước–sau",
            "",
            f"Bảng có {len(review)} bài, gồm các trường hợp cần rà và mẫu bổ sung chọn theo hash với seed `{REVIEW_SEED}`. Các dòng có quy tắc cụ thể trích đoạn ngay trước và sau quy tắc đó. Ký hiệu `↵` biểu diễn xuống dòng.",
            "",
            "| ID và bài nguồn | Lý do chọn | Ký tự trước → sau | Trước | Sau | Kết quả |",
            "|---|---|---:|---|---|---|",
        ]
    )
    for label, row in review:
        article = row["article"]
        before, after = article["text"], row["cleaned"]
        before_snippet, after_snippet = review_excerpt(label, row)
        result = f"Loại · {row['drop']}" if row["drop"] else "Giữ"
        title = html.escape(article["title"]).replace("|", "&#124;")
        lines.append(
            f"| [{article['id']} · {title}]({article['url']}) | {label} | {len(before):,} → {len(after):,} | "
            f"{before_snippet} | {after_snippet} | {result} |"
        )
    lines.extend(
        [
            "",
            "Chạy lại từ thư mục dự án.",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe -B .\\data\\clean_vi_wikipedia.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/ngay-2/wiki-vi-tap-con-tho.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ngay-2"))
    args = parser.parse_args()

    input_bytes = args.input.read_bytes()
    rows, kept = [], []
    for line in input_bytes.splitlines():
        article = json.loads(line)
        cleaned, changes = clean_text(article["text"])
        drop = None
        if not cleaned:
            drop = "Rỗng"
        elif len(cleaned) < MIN_CHARS:
            drop = "Quá ngắn"
        else:
            kept.append({**article, "text": cleaned})
        rows.append({"article": article, "cleaned": cleaned, "changes": changes, "drop": drop})

    review = choose_review(rows)
    output_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept).encode("utf-8")
    report = build_report(rows, review, input_bytes, output_bytes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "wiki-vi-tap-con-sach.jsonl").write_bytes(output_bytes)
    (args.output_dir / "bao-cao-lam-sach.md").write_text(report, encoding="utf-8")
    print(f"Input={len(rows):,}. Kept={len(kept):,}. Dropped={len(rows) - len(kept):,}. Reviewed={len(review)}.")


if __name__ == "__main__":
    main()

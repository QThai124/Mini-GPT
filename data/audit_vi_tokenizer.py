"""Verify tokenizer v1 against all article splits and report measured sizes."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from vi_tokenizer import load_text_tokenizer


def encode_and_check(tokenizer, text, reserved, label):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not reserved.isdisjoint(ids):
        raise ValueError(f"Reserved token ID produced while encoding {label}")
    expected = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    if decoded != expected:
        raise ValueError(f"Round-trip mismatch in {label}")
    return ids, decoded


def audit_split(path, metadata, tokenizer, reserved):
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != metadata["sha256"]:
        raise ValueError(f"{path} differs from the split manifest")
    article_ids, text_bytes, token_count = [], 0, 0
    for line in raw.splitlines():
        article = json.loads(line)
        article_id = article["id"]
        ids, _ = encode_and_check(tokenizer, article["text"], reserved, f"{path.name}/{article_id}")
        article_ids.append(article_id)
        text_bytes += len(article["text"].encode("utf-8"))
        token_count += len(ids)
    count = len(article_ids)
    if article_ids != metadata["article_ids"] or count != metadata["article_count"]:
        raise ValueError(f"Article IDs or count differ from the split manifest in {path}")
    if text_bytes != metadata["text_bytes"]:
        raise ValueError(f"Text byte count differs from the split manifest in {path}")
    return {
        "articles": count,
        "text_bytes_utf8": text_bytes,
        "content_tokens": token_count,
        "expected_targets_with_eos": token_count + count,
        "round_trip_passed": count,
        "articles_with_reserved_ids_in_text": 0,
        "sha256": checksum,
    }


def build_report(result):
    columns = ("articles", "text_bytes_utf8", "content_tokens", "expected_targets_with_eos")

    def format_count(value):
        return f"{value:,}".replace(",", ".")

    lines = [
        "# Kiểm tra tokenizer v1 và thống kê corpus",
        "",
        f"Đã nạp lại tokenizer v1 và kiểm tra giải mã trên **{format_count(result['total']['articles'])} bài**. Tất cả khớp văn bản chuẩn hóa NFC/LF và 0 bài phát sinh ID dành riêng trong nội dung.",
        "",
        "| Tập | Số bài | Byte UTF-8 của text | Token nội dung | Target dự kiến có EOS |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in (*result["splits"].items(), ("**Tổng**", result["total"])):
        lines.append(f"| {name} | " + " | ".join(format_count(stats[key]) for key in columns) + " |")
    lines.extend(
        [
            "",
            "Byte chỉ tính trường `text`. Token nội dung được đếm trước khi chèn token đặc biệt. Mỗi bài thêm một EOS làm target. BOS cung cấp ngữ cảnh đầu bài. Số target trên dùng để đối chiếu DataLoader ngày 3.",
            "",
            "Đã thử thêm câu tiếng Việt có tên riêng và dấu câu, dấu Unicode dạng tách rời, xuống dòng CRLF và văn bản chứa các chuỗi `<bos>`, `<eos>`, `<pad>`. Mọi trường hợp đều giải mã khớp văn bản sau chuẩn hóa.",
            "",
            "## Nạp tokenizer để mã hóa văn bản và prompt",
            "",
            "Dùng `load_text_tokenizer` để xử lý các chuỗi như `<pad>` trong văn bản dưới dạng ký tự thông thường. Hàm đặt `encode_special_tokens=True` sau khi nạp vì cờ này thuộc cấu hình lúc chạy. Pipeline chủ động chèn ID BOS, EOS và PAD theo hợp đồng batch. [API Hugging Face Tokenizers](https://github.com/huggingface/tokenizers/blob/main/bindings/python/src/tokenizer.rs).",
            "",
            "```python",
            "from data.vi_tokenizer import load_text_tokenizer",
            'tokenizer = load_text_tokenizer("outputs/ngay-2/tokenizer-v1/tokenizer.json")',
            'ids = tokenizer.encode("Đà Nẵng có nắng.", add_special_tokens=False).ids',
            "```",
            "",
            f"SHA-256 tokenizer `{result['tokenizer_sha256']}`. [Thống kê dạng JSON và ID của các ví dụ](thong-ke-corpus-v1.json).",
            "",
            "Chạy lại từ thư mục dự án.",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe -B .\\data\\audit_vi_tokenizer.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=Path("outputs/ngay-2/splits"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("outputs/ngay-2/tokenizer-v1"))
    args = parser.parse_args()

    tokenizer_path = args.tokenizer_dir / "tokenizer.json"
    tokenizer_config = json.loads((args.tokenizer_dir / "thong-so-tokenizer-v1.json").read_text(encoding="utf-8"))
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer_sha256 != tokenizer_config["tokenizer_sha256"]:
        raise ValueError("Tokenizer does not match the recorded checksum")
    manifest_bytes = (args.splits_dir / "manifest-chia-tap.json").read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != tokenizer_config["training_input"]["split_manifest_sha256"]:
        raise ValueError("Split manifest differs from the one used to train the tokenizer")
    manifest = json.loads(manifest_bytes)
    tokenizer = load_text_tokenizer(tokenizer_path)
    special_ids = tokenizer_config["special_token_ids"]
    if tokenizer.get_vocab_size() != tokenizer_config["vocab_size"] or any(
        tokenizer.token_to_id(token) != token_id for token, token_id in special_ids.items()
    ):
        raise ValueError("Vocabulary or special token IDs differ from the tokenizer configuration")
    reserved = set(special_ids.values())

    probes = {
        "proper_names_and_punctuation": "Hà Nội, Đà Nẵng! Ngày 12?",
        "combining_marks_and_newlines": "Ha\u0300 No\u0302\u0323i.\r\n\r\nĐà Nẵng có nắng.",
        "literal_special_tokens": "Mẫu <bos> và <eos> với <pad>.",
    }
    checked_probes = {}
    for label, text in probes.items():
        ids, decoded = encode_and_check(tokenizer, text, reserved, label)
        checked_probes[label] = {"text": text, "ids": ids, "decoded": decoded}

    stats = {}
    for name, record in manifest["splits"].items():
        stats[name] = audit_split(args.splits_dir / record["file"], record, tokenizer, reserved)
        print(
            f"{name}: {stats[name]['articles']:,} articles, {stats[name]['content_tokens']:,} content tokens",
            flush=True,
        )
    total = {
        key: sum(split[key] for split in stats.values())
        for key in (
            "articles",
            "text_bytes_utf8",
            "content_tokens",
            "expected_targets_with_eos",
            "round_trip_passed",
            "articles_with_reserved_ids_in_text",
        )
    }
    result = {
        "version": "v1",
        "tokenizer_sha256": tokenizer_sha256,
        "split_manifest_sha256": manifest_sha256,
        "encode_special_tokens": True,
        "probes": checked_probes,
        "splits": stats,
        "total": total,
    }
    # The v1 manifest records the checksum of this CRLF file.
    (args.tokenizer_dir / "thong-ke-corpus-v1.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n"
    )
    (args.tokenizer_dir / "bao-cao-kiem-tra-v1.md").write_text(build_report(result), encoding="utf-8")
    print(f"PASS: {total['round_trip_passed']:,} articles and {len(checked_probes)} probes round-trip correctly.")


if __name__ == "__main__":
    main()

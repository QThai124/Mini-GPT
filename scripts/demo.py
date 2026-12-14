"""Offline text completion from a verified inference bundle.

By default it decodes as the desktop app does (``inference.defaults.app_settings``):
greedy with repetition filters, stopping at the end of the first sentence.
--sample draws tokens with --temperature, --top-k, --top-p and --seed instead.
Like the app, it reads the opening of the subject's Wikipedia article before the
prompt when the reference index is installed (--no-reference turns this off).
"""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

from evaluate.generation import GenerationConfig
from evaluate.next_token import format_distribution
from inference.defaults import app_grounding, app_settings, default_continuation_bundle, free_settings
from inference.engine import InferenceEngine
from inference.grounding import DEFAULT_INDEX, installed_reference
from inference.prompt_check import warning_text
from train.common import write_json


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=default_continuation_bundle())
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--prompt", default="Hà Nội là")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument(
        "--sample", action="store_true", help="Sample with the settings below instead of the app's greedy decoding"
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw", action="store_true", help="Disable demo repetition and UTF-8 constraints")
    parser.add_argument("--full-length", action="store_true", help="Do not stop at the end of the first sentence")
    parser.add_argument(
        "--next-token",
        type=int,
        metavar="K",
        help="Also print the K most likely next tokens after the prompt alone: raw (T=1) and "
        "after the settings above",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help=f"Wikipedia reference index read before the prompt (default {DEFAULT_INDEX}, if installed)",
    )
    parser.add_argument("--no-reference", action="store_true", help="continue the prompt alone")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.bundle / "bundle.json").is_file():
        parser.exit(
            2,
            f"Không tìm thấy mô hình ở {args.bundle}. Repository không chứa trọng số; "
            "tải gói mô hình theo bước 1 của START_HERE.md.\n",
        )
    try:
        engine = InferenceEngine(args.bundle, device=args.device)
        context = engine.manifest['batch_contract']['context_length']
        if args.sample:
            settings = GenerationConfig(
                max_new_tokens=args.tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                valid_utf8=True,
                context_length=context,
                use_kv_cache=engine.use_kv_cache,
                heal_trailing_space=True,
                stop_at_sentence_end=not args.full_length,
            )
        else:
            settings = app_settings(
                context,
                max_new_tokens=args.tokens,
                stop_at_sentence_end=not args.full_length,
                use_kv_cache=engine.use_kv_cache,
            )
        if args.raw:
            settings = replace(settings, repetition_penalty=1.0, no_repeat_ngram_size=0, valid_utf8=False)
        distribution = (
            engine.next_token_distribution(args.prompt, settings, top=args.next_token)
            if args.next_token is not None
            else None
        )
        check = engine.check_prompt(args.prompt)
        reference = None if args.no_reference else installed_reference(args.reference)
        grounding = app_grounding(reference) if reference is not None else None
        if grounding:
            result = grounding.complete(engine, args.prompt, settings)
        elif args.sample:
            result = engine.complete(args.prompt, settings)
        else:
            result = engine.complete(args.prompt, free_settings(settings))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Không thể sinh văn bản: {error}\n")
    if distribution is not None:
        print(format_distribution(distribution))
        print()
        result["next_token"] = distribution
    if check is not None:
        result["prompt_check"] = check
    if warning_text(check):
        print(f"[Cảnh báo] {warning_text(check)}", file=sys.stderr)
    if grounding:
        source, subjects = result["grounding"]["source"], result["grounding"]["subjects"]
        shared = result["grounding"].get("shared_name")
        if source and distribution is not None:
            print("[Ghi chú] Bảng token tiếp theo tính trên đoạn mở đầu, chưa có đoạn nguồn.", file=sys.stderr)
        print(
            (
                f"[Nguồn] {'Một câu của' if 'sentence' in source else 'Đoạn đầu'} bài Wikipedia «{source['title']}» "
                f"{source['url']}"
                if source
                else (
                    f"[Nguồn] «{shared['name']}» là tên của nhiều bài Wikipedia (như "
                    f"{', '.join('«' + title + '»' for title in shared['titles'])}); gõ đủ tên bài để tra. "
                    "Mô hình tự viết."
                    if shared
                    else (
                        f"[Nguồn] Không có bài Wikipedia «{subjects[0]}»; mô hình tự viết."
                        if subjects
                        else "[Nguồn] Không nhận ra chủ thể để tra Wikipedia; mô hình tự viết."
                    )
                )
            ),
            file=sys.stderr,
        )
    print(result["text"])
    if result["context_truncated"]:
        print(f"[Chỉ {settings.context_length} token cuối được dùng làm ngữ cảnh.]", file=sys.stderr)
    if args.output:
        write_json(args.output, result)


if __name__ == "__main__":
    main()

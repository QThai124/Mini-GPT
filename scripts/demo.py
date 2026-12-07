"""Offline text completion from a verified inference bundle."""

import argparse
from pathlib import Path
import sys

from evaluate.generation import GenerationConfig
from evaluate.next_token import format_distribution
from inference.engine import InferenceEngine
from inference.prompt_check import warning_text
from train.common import write_json


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    preferred=Path('artifacts/models/gpt-quality-v3')
    parser.add_argument("--bundle", type=Path, default=preferred if preferred.exists() else Path("artifacts/models/gpt-large-v2"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--prompt", default="Hà Nội là")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Disable demo repetition and UTF-8 constraints")
    parser.add_argument("--next-token", type=int, metavar="K",
                        help="Also print the K most likely next tokens: raw (T=1) and after the settings above")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        engine = InferenceEngine(args.bundle, device=args.device)
        settings = GenerationConfig(max_new_tokens=args.tokens, temperature=args.temperature, top_k=args.top_k,
            top_p=args.top_p, seed=args.seed, greedy=args.greedy, repetition_penalty=1.0 if args.raw else 1.15,
            no_repeat_ngram_size=0 if args.raw else 3, valid_utf8=not args.raw,
            context_length=engine.manifest['batch_contract']['context_length'], heal_trailing_space=True)
        distribution = (engine.next_token_distribution(args.prompt, settings, top=args.next_token)
                        if args.next_token is not None else None)
        check = engine.check_prompt(args.prompt)
        result = engine.complete(args.prompt, settings)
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
    print(result["text"])
    if result["context_truncated"]:
        print(f"[Chỉ {settings.context_length} token cuối được dùng làm ngữ cảnh.]", file=sys.stderr)
    if args.output:
        write_json(args.output, result)


if __name__ == "__main__":
    main()

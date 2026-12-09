"""Generate the four shared prompts or one user-provided prompt."""

import argparse
from pathlib import Path

import torch

from data.run_ngram_baseline import PROMPTS
from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from train.checkpoint import verified_checkpoint
from train.common import file_hash, read_json, resolve_device, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--valid-utf8", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = resolve_device(args.device)
    model, saved = verified_checkpoint(args.checkpoint, Path.cwd(), args.manifest, device)
    manifest = read_json(args.manifest)
    tokenizer = load_text_tokenizer(manifest["tokenizer"]["file"], expected_sha256=manifest["tokenizer"]["sha256"])
    prompts = PROMPTS if args.prompt is None else [args.prompt]
    examples = []
    for i, prompt in enumerate(prompts):
        config = GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                  top_k=args.top_k, top_p=args.top_p, seed=args.seed + i, greedy=args.greedy,
                                  repetition_penalty=args.repetition_penalty,
                                  no_repeat_ngram_size=args.no_repeat_ngram_size, valid_utf8=args.valid_utf8,
                                  context_length=manifest["batch_contract"]["context_length"])
        examples.append(generate(model, tokenizer, prompt, config, special_ids=manifest["tokenizer"]["special_token_ids"],
                                 device=device))
    write_json(args.output, {"checkpoint_sha256": file_hash(args.checkpoint),
                             "provenance": saved["provenance"], "examples": examples})
    print(f"Saved {len(examples)} examples to {args.output}")


if __name__ == "__main__":
    main()

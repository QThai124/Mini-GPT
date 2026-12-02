"""Generate paired samples for the repetition-scope decoding variant on one checkpoint.

Both arms use the locked continuation decoder; the only difference is
``repetition_scope``: "sequence" (prompt and generated tokens are penalized,
the locked setting) versus "generated" (only new tokens are penalized).
Outputs the 56 non-acceptance prompts at the locked seed for blind review, plus
multi-seed automatic diagnostics on development/regression prompts. The
diagnostics describe decoder behaviour only; they are not a quality score.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import platform
import re
import time

import torch

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json

WORD = re.compile(r"[^\W_]+")
SCOPES = ("sequence", "generated")


def words(text):
    return WORD.findall(text.lower())


def diagnostics(prompt, continuation):
    tokens = words(continuation)[:32]
    grams = list(zip(tokens, tokens[1:], tokens[2:]))
    prompt_words = set(words(prompt))
    return dict(repeated_word_trigram=len(grams) != len(set(grams)),
                newline="\n" in continuation,
                prompt_word_reuse=sum(t in prompt_words for t in tokens) / max(1, len(tokens)),
                words=len(tokens))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--manifest", type=Path, default=Path("outputs/continuation-news-augmentation-v2/augmented-manifest.json"))
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--native-sha256", required=True)
    p.add_argument("--diagnostic-seeds", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if file_hash(a.checkpoint) != a.checkpoint_sha256 or file_hash(a.native) != a.native_sha256:
        raise ValueError("Input checksum differs")
    began = time.time()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = load_checkpoint(a.checkpoint)
    model = create_model({**saved["model_config"], "attention_backend": "manual"}).to(a.device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    manifest = read_json(a.manifest)
    tokenizer = load_text_tokenizer(manifest["tokenizer"]["file"], expected_sha256=manifest["tokenizer"]["sha256"])
    special = manifest["tokenizer"]["special_token_ids"]
    spec = read_json("configs/continuation_eval.json")
    fairy = read_json("configs/continuation_fairytale_probe.json")
    native = read_json(a.native)
    prompts = spec["development"] + spec["regression"] + fairy["prompts"] + native["prompts"]
    if len(prompts) != 56 or len({x["id"] for x in prompts}) != 56:
        raise ValueError("Expected the 56 non-acceptance prompts")
    locked = GenerationConfig(**spec["generation"])
    if locked.repetition_scope != "sequence":
        raise ValueError("Locked decoder must keep the whole-sequence penalty")
    a.output.mkdir(parents=True)

    def run(prompt, config):
        return generate(model, tokenizer, prompt, config, special_ids=special, device=a.device)

    for scope in SCOPES:
        config = replace(locked, repetition_scope=scope)
        rows = [{**run(x["prompt"], config), **{k: v for k, v in x.items() if k not in ("reference",)}} for x in prompts]
        (a.output / f"samples-{scope}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    probe = spec["development"] + spec["regression"]
    seeds = [locked.seed + i for i in range(a.diagnostic_seeds)]
    per_sample = []
    for x in probe:
        for seed in seeds:
            first = {}
            for scope in SCOPES:
                r = run(x["prompt"], replace(locked, seed=seed, repetition_scope=scope))
                first[scope] = r["new_token_ids"][:1]
                per_sample.append(dict(id=x["id"], group=x.get("group"), seed=seed, scope=scope,
                                       stop=r["stop"], **diagnostics(r["normalized_prompt"], r["continuation"])))
            per_sample[-1]["first_token_differs"] = per_sample[-2]["first_token_differs"] = first["sequence"] != first["generated"]
    summary = {}
    for scope in SCOPES:
        rows = [r for r in per_sample if r["scope"] == scope]
        summary[scope] = dict(samples=len(rows),
                              repeated_word_trigram_rate=sum(r["repeated_word_trigram"] for r in rows) / len(rows),
                              newline_rate=sum(r["newline"] for r in rows) / len(rows),
                              mean_prompt_word_reuse=sum(r["prompt_word_reuse"] for r in rows) / len(rows),
                              stops=dict(Counter(r["stop"] for r in rows)))
    summary["first_token_differs_rate"] = sum(r["first_token_differs"] for r in per_sample if r["scope"] == "sequence") / (len(per_sample) // 2)
    receipt = dict(
        schema="decoding-scope-samples-v1", variant="repetition_scope=generated (new decoder variant)",
        locked_config=dict(spec["generation"]), checkpoint=a.checkpoint.as_posix(), checkpoint_sha256=a.checkpoint_sha256,
        evaluation_spec_sha256=file_hash("configs/continuation_eval.json"),
        fairytale_spec_sha256=file_hash("configs/continuation_fairytale_probe.json"), native_spec_sha256=a.native_sha256,
        generation_module_sha256=file_hash("evaluate/generation.py"), device=a.device, attention_backend="manual",
        torch=torch.__version__, python=platform.python_version(), packet_prompts=len(prompts), diagnostic_seeds=seeds,
        diagnostics=summary, diagnostics_note="Automatic decoder diagnostics on 28 development/regression prompts; not a rubric score.",
        human_review_received=False, seconds=round(time.time() - began, 1))
    (a.output / "diagnostics-per-sample.json").write_text(json.dumps(per_sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (a.output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

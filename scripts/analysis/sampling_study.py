"""Fixed qualitative decoding comparison; never selects a checkpoint using test."""

import argparse
from pathlib import Path
import time

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from train.common import write_json

PROMPTS = ("Hà Nội là", "Việt Nam có", "Trí tuệ nhân tạo", "Trong tương lai")
PROFILES = {
    "greedy": {"greedy": True},
    "temperature_0.7": {"temperature": 0.7},
    "temperature_1.0": {"temperature": 1.0},
    "temperature_1.3": {"temperature": 1.3},
    "top_k_40": {"temperature": 0.8, "top_k": 40},
    "top_p_0.9": {"temperature": 0.8, "top_p": 0.9},
    "demo": {
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 3,
        "valid_utf8": True,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/sampling-study"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    design = {
        "models": ["lstm-v2", "gpt-small-v2", "gpt-medium-v2", "gpt-large-v2"],
        "prompts": PROMPTS,
        "seeds": [42, 43, 44, 45],
        "tokens": 48,
        "profiles": PROFILES,
        "device": "cpu",
        "purpose": "qualitative decoding comparison",
        "warning": "No checkpoint, model or hyperparameter selection from held-out test.",
    }
    write_json(args.output / "design.json", design)
    all_results = []
    for model in design["models"]:
        engine = InferenceEngine(Path("artifacts/models") / model)
        # Full profile study for the fixed default; common unfiltered sampling for all architectures.
        profiles = (
            PROFILES
            if model == "gpt-large-v2"
            else {"temperature_1.0": PROFILES["temperature_1.0"], "demo": PROFILES["demo"]}
        )
        for profile, values in profiles.items():
            for i, prompt in enumerate(PROMPTS):
                config = GenerationConfig(max_new_tokens=48, seed=42 + i, **values)
                start = time.perf_counter()
                result = engine.complete(prompt, config)
                ids = result["new_token_ids"]
                grams = [tuple(ids[j : j + 3]) for j in range(max(0, len(ids) - 2))]
                result.update(
                    model=model,
                    profile=profile,
                    seconds=time.perf_counter() - start,
                    repeated_trigram_fraction=1 - len(set(grams)) / len(grams) if grams else 0,
                    replacement_characters=result["text"].count("\ufffd"),
                )
                all_results.append(result)
                write_json(args.output / f"{model}-{profile}-{i}.json", result)
        print(model, "completed", flush=True)
    write_json(args.output / "results.json", all_results)
    rows = [
        "# Fixed decoding study",
        "",
        "All samples are retained. Repeated trigram fraction is a token-level diagnostic, not a human quality score.",
        "",
    ]
    for r in all_results:
        rows += [
            f"## {r['model']} / {r['profile']} / seed {r['config']['seed']}",
            "",
            f"Prompt: {r['prompt']}",
            "",
            r["text"],
            "",
            f"Repeated trigram fraction: {r['repeated_trigram_fraction']:.4f}; replacement characters: {r['replacement_characters']}",
            "",
        ]
    (args.output / "samples.md").write_text("\n".join(rows), encoding="utf-8")


if __name__ == "__main__":
    main()

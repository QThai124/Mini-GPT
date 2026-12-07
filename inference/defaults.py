"""Which continuation bundle the app opens, and how it decodes.

``gpt-wiki-v4`` is optional: without it every path falls back to the v3
bundle, then to GPT-L v2.
"""

from pathlib import Path

from evaluate.generation import GenerationConfig

MODEL_DIR = Path("artifacts/models")
# Text-completion bundles, preferred first.
CONTINUATION_ORDER = ("gpt-wiki-v4", "gpt-quality-v3", "gpt-large-v2")


def default_continuation_bundle(model_dir=MODEL_DIR):
    """Directory of the preferred installed continuation bundle; the last fallback if none is installed."""
    model_dir = Path(model_dir)
    installed = [name for name in CONTINUATION_ORDER if (model_dir / name / "bundle.json").is_file()]
    return model_dir / (installed[0] if installed else CONTINUATION_ORDER[-1])


def app_settings(context_length, *, max_new_tokens=48, stop_at_sentence_end=True, use_kv_cache=False):
    """Decoding of the desktop app and of ``scripts.demo`` without ``--sample``.

    Greedy with a repetition penalty of 1.15, a ban on repeated 3-grams and
    whole UTF-8 characters. On the 30 dev prompts of wiki-eval-v1 with
    gpt-wiki-v4 it fell into a stub-article template less often and named the
    right kind of subject more often than sampling at T=0.8 or T=0.5, and the
    filters removed the loops plain greedy fell into. The output is
    deterministic: the same prompt gives the same text.
    """
    return GenerationConfig(max_new_tokens=max_new_tokens, greedy=True, temperature=0.8,
                            repetition_penalty=1.15, no_repeat_ngram_size=3, valid_utf8=True,
                            context_length=context_length, use_kv_cache=use_kv_cache,
                            heal_trailing_space=True, stop_at_sentence_end=stop_at_sentence_end)


def app_grounding(index):
    """How the app reads the subject's Wikipedia passage before the prompt (see inference.grounding)."""
    from inference.grounding import Grounding
    return Grounding(index, clean=False)

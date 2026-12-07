"""Which model bundle the demos open first.

``gpt-wiki-v4`` is optional: without it every path falls back to the v3
bundle of the course package, then to GPT-L v2.
"""

from pathlib import Path

MODEL_DIR = Path("artifacts/models")
# Text-completion bundles, preferred first.
CONTINUATION_ORDER = ("gpt-wiki-v4", "gpt-quality-v3", "gpt-large-v2")
# The desktop demo opens an instruction bundle first when one is installed.
GUI_ORDER = ("gpt-instruction-v5", "gpt-instruction-v4", *CONTINUATION_ORDER)


def first_available(names, order):
    """The first entry of ``order`` found in ``names``, else the first of ``names`` (None when empty)."""
    names = list(names)
    return next((name for name in order if name in names), names[0] if names else None)


def default_continuation_bundle(model_dir=MODEL_DIR):
    """Directory of the preferred installed continuation bundle; the last fallback if none is installed."""
    model_dir = Path(model_dir)
    installed = [name for name in CONTINUATION_ORDER if (model_dir / name / "bundle.json").is_file()]
    return model_dir / (installed[0] if installed else CONTINUATION_ORDER[-1])

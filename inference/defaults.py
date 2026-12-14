"""Which continuation bundle the app opens, and how it decodes.

``gpt-wiki-v5`` is preferred; without it every path falls back to
``gpt-wiki-v4``, then to the v3 bundle, then to GPT-L v2.
"""

from dataclasses import replace
from pathlib import Path

from evaluate.generation import GenerationConfig

MODEL_DIR = Path("artifacts/models")
# Text-completion bundles, preferred first.
CONTINUATION_ORDER = ("gpt-wiki-v5", "gpt-wiki-v4", "gpt-quality-v3", "gpt-large-v2")


def default_continuation_bundle(model_dir=MODEL_DIR):
    """Directory of the preferred installed continuation bundle; the last fallback if none is installed."""
    model_dir = Path(model_dir)
    installed = [name for name in CONTINUATION_ORDER if (model_dir / name / "bundle.json").is_file()]
    return model_dir / (installed[0] if installed else CONTINUATION_ORDER[-1])


def app_settings(context_length, *, max_new_tokens=64, stop_at_sentence_end=True, use_kv_cache=False):
    """Decoding of the desktop app and of ``scripts.demo`` without ``--sample``.

    Greedy with a repetition penalty of 1.15, a ban on repeated 3-grams and
    whole UTF-8 characters. On the 30 dev prompts of wiki-eval-v1 with
    gpt-wiki-v4 it fell into a stub-article template less often and named the
    right kind of subject more often than sampling at T=0.8 or T=0.5, and the
    filters removed the loops plain greedy fell into. The output is
    deterministic: the same prompt gives the same text.

    With a Wikipedia passage before the prompt three rules keep a copy of the
    passage faithful (see ``GenerationConfig``): the ban lets the new tokens
    write a 3-gram as often as the passage has it (``passage_ngrams``; without
    that a name the prompt already used came out misspelled), a number must be
    the one that follows the same three tokens in the passage
    (``passage_number_context``), and the words that come next in the passage
    get a bonus of 2 (``passage_follow``). Up to 64 new tokens, so that a long
    opening sentence of an article is not cut.
    """
    return GenerationConfig(max_new_tokens=max_new_tokens, greedy=True, temperature=0.8,
                            repetition_penalty=1.15, no_repeat_ngram_size=3, valid_utf8=True,
                            context_length=context_length, use_kv_cache=use_kv_cache,
                            heal_trailing_space=True, stop_at_sentence_end=stop_at_sentence_end,
                            passage_ngrams=True, passage_number_context=3, passage_follow=2.0)


# Bonus of ``passage_follow`` when the passage is one sentence that opens with the prompt's own words.
SENTENCE_FOLLOW = 8.0


def sentence_settings(config):
    """``config`` for a passage that is one sentence opening with the prompt's own words (see
    inference.passage_choice): the continuation is that sentence's own, so the copy is held to it harder
    (``passage_follow`` 8 instead of 2) and to the place being copied (``passage_follow_place``). With the
    article's opening as the passage this would force a copy of a sentence that does not answer the prompt."""
    return replace(config, passage_follow=SENTENCE_FOLLOW, passage_follow_place=True)


# Beam width for a prompt that gets no passage (see ``free_settings``).
FREE_BEAM = 4


def free_settings(config):
    """``config`` for a prompt written without a passage: beam search of width FREE_BEAM over the same scores
    (``evaluate.generation.generate_beam``). On two rounds of free openings read blind, the passage-tuned
    model's beam text was preferred to its greedy text 28 to 8 and 26 to 9; with gpt-wiki-v4 the difference
    was not clear (19 to 11). With a passage the copy rules decide, and beam search is not used."""
    return replace(config, beam_width=FREE_BEAM)


# A prompt without "là" that no other rule gives a passage is read by its leading words ("Cá voi xanh có thể";
# ``Grounding.titled``); the text is kept only as a copy of that article's passage.
LEADING_TITLES = True


def app_grounding(index):
    """How the app reads the subject's Wikipedia passage before the prompt (see inference.grounding). A subject
    followed by words before "là" ("Hà Nội hiện là") is looked up without them; without "là" the leading words
    that an article is titled with are the subject (LEADING_TITLES)."""
    from inference.grounding import Grounding
    return Grounding(index, clean=False, words=True, titles=LEADING_TITLES)

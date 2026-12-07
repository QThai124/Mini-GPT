"""Put the opening of the prompt subject's Wikipedia article before the prompt.

The model is unchanged. The passage comes from the local reference index
(Vietnamese Wikipedia, 2023) and is read as an earlier paragraph of the same
text, separated by a blank line as paragraphs are in the training data. It is
not part of the returned text; the result records which article was used.

The subject is the text before the first word "là" ("la" in a prompt typed
without accents). Pronouns, kinship words and phrases such as "Mẹ tôi" or "Hôm
nay" are not subjects. A prompt without that word is looked up by its leading
run of two to eight capitalized words ("Stephen King sinh năm"), so ordinary
openings such as "Ngày xửa ngày xưa" find nothing. ``ReferenceSearch.article``
resolves the name: an exact title, else the title, short name ("Messi"), other
name ("Sài Gòn") or, in a prompt typed without any accents, accentless spelling
("Ha Noi la") of one clearly best-known article; an ambiguous name leaves the
prompt without a passage.
"""

from pathlib import Path
import re

from inference.retrieval import ReferenceSearch, has_accents, normalize, written

DEFAULT_INDEX = Path("artifacts/knowledge/wiki-reference-v3-alias")
SEPARATOR = "\n\n"
_COPULA = re.compile(r" là(?!\w)")
_COPULA_FOLDED = re.compile(r" la(?!\w)")
# Subjects that are not names: pronouns, kinship words and everyday phrases ("Anh là người tốt" is not about
# England), and two-word subjects ending in a pronoun or demonstrative ("Mẹ tôi", "Cô ấy"). Longer ones may be
# titles ("Làng Vũ Đại ngày ấy").
_PRONOUNS = set("tôi tao tớ mình ta anh em chị ông bà cô chú bác cậu dì thím mợ cháu con nó họ hắn bạn mày "
                "ai đây đó đấy kia này".split()) | {
    "chúng tôi", "chúng ta", "chúng mình", "chúng em", "chúng nó", "các bạn", "các anh", "các chị", "các em",
    "các ông", "các bà", "mọi người", "người ta", "cái này", "cái đó", "việc này", "việc đó", "điều này",
    "điều đó", "điều quan trọng", "vấn đề", "hôm nay", "hôm qua", "ngày mai", "bây giờ", "lúc này"}
_PRONOUN_ENDS = {"tôi", "tao", "tớ", "mình", "ta", "em", "ấy", "này", "kia", "đó", "đấy", "nọ"}
_PRONOUNS_FOLDED = {normalize(p) for p in _PRONOUNS}
_EDGE = ".,;:!?\"'“”‘’()[]…"
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def installed_reference(path=None):
    """``path`` if given, else the default index when it is installed, else None."""
    if path is not None:
        return Path(path)
    return DEFAULT_INDEX if (DEFAULT_INDEX / "index.json").is_file() else None


def is_pronoun(subject):
    """Whether ``subject`` is a pronoun, a kinship word or a phrase like "Mẹ tôi", "Hôm nay", not a name."""
    words = written(subject).split()
    if not words:
        return True
    if " ".join(words) in _PRONOUNS or (len(words) <= 2 and words[-1] in _PRONOUN_ENDS):
        return True
    return not has_accents(subject) and normalize(subject) in _PRONOUNS_FOLDED


def subject_candidates(prompt):
    """Names to look up for ``prompt``, longest first. A prompt typed without accents may use "la" for "là".
    Pronouns and phrases like "Mẹ tôi" are not looked up."""
    text = " ".join(prompt.split())
    match = _COPULA.search(text) or (None if has_accents(text) else _COPULA_FOLDED.search(text))
    if match:
        subject = text[:match.start()].strip(" ,;:")
        return [subject] if subject and not is_pronoun(subject) else []
    run = []
    for word in text.split()[:8]:
        word = word.strip(_EDGE)
        if not word or not word[0].isupper():
            break
        run.append(word)
    return [" ".join(run[:n]) for n in range(len(run), 1, -1)]


def strip_parentheses(text):
    """``text`` without parenthesized asides (pronunciations, other spellings, dates)."""
    previous = None
    while previous != text:
        previous, text = text, re.sub(r"\s*\([^()]*\)", "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return " ".join(text.split())


def fit_passage(text, tokenizer, budget):
    """The longest run of whole leading sentences of ``text`` within ``budget`` tokens;
    the first sentence cut at a word boundary when it alone is too long; None if nothing fits."""
    count = lambda part: len(tokenizer.encode(part, add_special_tokens=False).ids)
    sentences = [s for s in _SENTENCE_END.split(text.strip()) if s]
    kept = []
    for sentence in sentences:
        if count(" ".join(kept + [sentence])) > budget:
            break
        kept.append(sentence)
    if kept:
        return " ".join(kept)
    words = sentences[0].split() if sentences else []
    while words and count(" ".join(words)) > budget:
        words.pop()
    return " ".join(words) or None


def generation_budget(tokenizer, prompt, config):
    """Tokens left for the passage and separator when ``prompt`` and every new token fit the context."""
    return config.context_length - 1 - len(tokenizer.encode(prompt, add_special_tokens=False).ids) \
        - config.max_new_tokens


class Grounding:
    def __init__(self, index=DEFAULT_INDEX, *, clean=False, search=None):
        self.search = search if search is not None else ReferenceSearch(index)
        self.clean = clean
        self.info = {"index_sha256": self.search.meta["database_sha256"],
                     "corpus_date": self.search.meta.get("corpus_date"), "separator": SEPARATOR,
                     "strip_parentheses": clean}

    def prepare(self):
        """Build the search's name table now (about 7 seconds), so that the first short name, other name or
        accentless name looked up does not wait for it. Exact titles never need it."""
        names = getattr(self.search, "names", None)
        if names is not None:
            names()

    def source(self, prompt):
        """The article of the prompt's subject, or None."""
        accented = has_accents(prompt)
        for name in subject_candidates(prompt):
            found = self.search.article(name, accented=accented)
            if found is not None:
                return {**found, "subject": name}
        return None

    def context(self, prompt, tokenizer, budget):
        """(context text ending in the separator, source record), or (None, None) without a passage."""
        source = self.source(prompt)
        if source is None:
            return None, None
        text = strip_parentheses(source["excerpt"]) if self.clean else source["excerpt"]
        # Two tokens of slack: the passage and the separator are encoded together.
        passage = fit_passage(text, tokenizer,
                              budget - len(tokenizer.encode(SEPARATOR, add_special_tokens=False).ids) - 2)
        if passage is None:
            return None, None
        record = {key: source[key] for key in ("subject", "article_id", "title", "url")}
        record["match"] = source.get("match")  # how the name was found: "title", "short name", …
        return passage + SEPARATOR, {**record, "passage": passage}

    def complete(self, engine, prompt, config, *, cancel_event=None):
        """``engine.complete`` with the subject's passage as context; ``result["grounding"]`` lists the names
        looked up and the article used, if any."""
        context, source = self.context(prompt, engine.tokenizer, generation_budget(engine.tokenizer, prompt, config))
        result = engine.complete(prompt, config, cancel_event=cancel_event, context=context)
        result["grounding"] = {**self.info, "subjects": subject_candidates(prompt), "source": source}
        return result

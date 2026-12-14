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

One sentence takes the opening's place when it opens with the prompt's own
words (``inference.passage_choice``): a sentence of the subject's article that
goes on with the words after the subject ("Hà Nội có …"), or, for a prompt
without an article, a stored sentence of any article that opens with the whole
prompt ("Trong toán học, …"). The record then holds ``sentence`` and the
decoding is ``inference.defaults.sentence_settings``.

With ``words`` a subject may be followed by a few words before "là" ("Hà Nội
hiện là", "Bóng đá được coi là", ``worded_subject``). The article is the one
of the subject without those words, when its title is written as the subject
or the subject is typed as a name. A sentence of that article with the prompt's own
words is the passage if there is one; else the model reads the opening and the
prompt without the words ("Hà Nội là"), and what it writes is shown after the
prompt as typed; the record then holds ``read_as``.

A prompt typed without any accents whose article was found ("Ho Chi Minh la")
is read by the model as the article spells it ("Hồ Chí Minh là",
``accented_prompt``); the text again goes on from the prompt as typed.

With ``titles`` a prompt that still has no passage is read by its leading
words: the longest run of two to six words that an article is titled with
("Cá voi xanh có thể", "Tây du ký kể về"), or one capitalized word that the
index writes as a name ("Fansipan thuộc"), when a small word follows and
nothing in the prompt tells of the writer's own day (``Grounding.titled``).
The opening of that article is then the passage, or a sentence of it as for
any other subject. Such a subject is a guess, so the text is kept only as a
copy of the passage that goes on from the prompt (``kept_copy``: every word
it adds stands there, the prompt's words after the subject stand there right
before it, and it does not open with "là"); otherwise the prompt is written
as one without a passage.

A prompt that gets no passage is written by beam search
(``inference.defaults.free_settings``).
"""

from pathlib import Path
import re

from inference.defaults import free_settings, sentence_settings
from inference.retrieval import ReferenceSearch, article_names, has_accents, normalize, written

# Reference indexes, preferred first: the one with the name store and the sentence store, then the older one.
INDEX_ORDER = (Path("artifacts/knowledge/wiki-reference-v8"), Path("artifacts/knowledge/wiki-reference-v3-alias"))
DEFAULT_INDEX = INDEX_ORDER[0]
SEPARATOR = "\n\n"
_COPULA = re.compile(r" là(?!\w)")
_COPULA_FOLDED = re.compile(r" la(?!\w)")
# Subjects that are not names: pronouns, kinship words and everyday phrases ("Anh là người tốt" is not about
# England), and two-word subjects ending in a pronoun or demonstrative ("Mẹ tôi", "Cô ấy"). Longer ones may be
# titles ("Làng Vũ Đại ngày ấy").
_PRONOUNS = set(
    "tôi tao tớ mình ta anh em chị ông bà cô chú bác cậu dì thím mợ cháu con nó họ hắn bạn mày "
    "ai đây đó đấy kia này".split()
) | {
    "chúng tôi",
    "chúng ta",
    "chúng mình",
    "chúng em",
    "chúng nó",
    "các bạn",
    "các anh",
    "các chị",
    "các em",
    "các ông",
    "các bà",
    "mọi người",
    "người ta",
    "cái này",
    "cái đó",
    "việc này",
    "việc đó",
    "điều này",
    "điều đó",
    "điều quan trọng",
    "vấn đề",
    "hôm nay",
    "hôm qua",
    "ngày mai",
    "bây giờ",
    "lúc này",
}
_PRONOUN_ENDS = {"tôi", "tao", "tớ", "mình", "ta", "em", "ấy", "này", "kia", "đó", "đấy", "nọ"}
_PRONOUNS_FOLDED = {normalize(p) for p in _PRONOUNS}
_EDGE = ".,;:!?\"'“”‘’()[]…"
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def installed_reference(path=None):
    """``path`` if given, else the first installed index of INDEX_ORDER, else None."""
    if path is not None:
        return Path(path)
    return next((index for index in INDEX_ORDER if (index / "index.json").is_file()), None)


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
        subject = text[: match.start()].strip(" ,;:")
        return [subject] if subject and not is_pronoun(subject) else []
    run = []
    for word in text.split()[:8]:
        word = word.strip(_EDGE)
        if not word or not word[0].isupper():
            break
        run.append(word)
    return [" ".join(run[:n]) for n in range(len(run), 1, -1)]


# Words that may stand between a subject and "là" while the opening of the subject's article still answers the
# prompt: adverbs of time, aspect and addition and two hedges, as whole units. Left out on purpose: negation
# ("không phải là"), doubt ("có lẽ là", "được cho là"), the past ("từng là", "vốn là"), other names ("còn được
# gọi là") and "chính", which after a common noun means "main" ("Nguyên nhân chính là").
WORDS_BEFORE_COPULA = (
    "hiện nay",
    "hiện tại",
    "ngày nay",
    "được coi như",
    "được xem như",
    "được coi",
    "được xem",
    "hiện",
    "cũng",
    "còn",
    "vẫn",
    "luôn",
    "đang",
)
_BEFORE_COPULA = sorted((tuple(unit.split()) for unit in WORDS_BEFORE_COPULA), key=len, reverse=True)
# Typed small, none of these ends a name ("Nước Anh" does): a pronoun or demonstrative after other words ("Hiện
# ông đang là", "Thành phố này hiện là"), a negation or another adverb ("Việt Nam không được coi là").
_NOT_A_NAME_END = set(
    "tôi tao tớ mình ta anh em chị ông bà cô chú bác cậu nó họ hắn bạn chúng ấy này kia đó đấy nọ "
    "đây ai gì đâu nào vậy trên ra không chưa chẳng chả chỉ từng đã sẽ vốn thường lại mới thì mà "
    "rồi nay nên có".split()
)
# Alone before the words, none of these is a subject ("Nếu được coi là"), whatever article bears it as a title.
_NOT_A_LONE_SUBJECT = (
    set(
        "nếu khi và nhưng hay hoặc tuy dù vì do bởi với từ tại trong ngoài dưới sau trước giữa theo "
        "về cho của bằng qua ở đến tới như để rất hãy đừng mọi mỗi các những một nhiều ít tất "
        "cả".split()
    )
    | _NOT_A_NAME_END
)
# The article is taken when its title is written as the subject is typed, the first letter aside ("Bóng đá",
# "Pháp"; not «Lý Do», a person, for "Lý do"). Another article (reached by a short name, another name, a
# redirect, or a title in other capitals) is taken only for a subject typed as a name: its last word starts
# with a capital letter or a digit, and a lone word is one the index writes as a name: inside sentences it
# stands capitalized at least NAME_LEAST times in the first NAME_SAMPLE paragraphs that hold it, and small in
# at most NAME_SMALL of its uses ("Paris", "Samsung"; not "Sân", "Đội", "Biểu", which open a sentence as
# ordinary words and are parts of other people's names).
NAME_SAMPLE, NAME_LEAST, NAME_SMALL = 300, 5, 0.05
_INSIDE_SENTENCE = re.compile(r"[\w,;)\]”\"'’]$")


def _without_words(words, *, as_typed):
    """``words`` without the units of WORDS_BEFORE_COPULA at their end, and how many units were taken off."""
    kept, taken = list(words), 0
    while kept:
        tail = kept if as_typed else [word.lower() for word in kept]
        size = next((len(unit) for unit in _BEFORE_COPULA if tuple(tail[-len(unit) :]) == unit), 0)
        if not size:
            break
        del kept[-size:]
        taken += 1
    return kept, taken


def worded_subject(prompt):
    """(subject, the prompt without the words) for a prompt typed with accents that has words of
    WORDS_BEFORE_COPULA, typed small, between its subject and "là": ("Hà Nội", "Hà Nội là") for "Hà Nội hiện
    là". None without such words, or when what is left is nothing, is itself such words ("Ngày nay cũng là"), is
    a pronoun, holds a comma ("Ngoài ra, ông cũng là"), ends as no name does, or is one word that is no subject
    by itself ("Nếu được coi là")."""
    text = " ".join(prompt.split())
    match = _COPULA.search(text) if has_accents(text) else None
    if not match:
        return None
    kept, taken = _without_words(text[: match.start()].strip(" ,;:").split(), as_typed=True)
    if not taken or not kept or not _without_words(kept, as_typed=False)[0]:
        return None
    subject = " ".join(kept).strip(" ,;:")
    if (
        not subject
        or is_pronoun(subject)
        or "," in subject
        or subject.split()[-1] in _NOT_A_NAME_END
        or (len(kept) == 1 and subject.lower() in _NOT_A_LONE_SUBJECT)
    ):
        return None
    return subject, subject + text[match.start() :]


def written_as_name(search, word):
    """Whether the index writes the lone word ``word`` as a name (NAME_SAMPLE, NAME_LEAST, NAME_SMALL)."""
    folded = normalize(word)
    if not folded or " " in folded:
        return False
    pattern = re.compile(r"(?<!\w)(?:" + re.escape(word) + "|" + re.escape(word.lower()) + r")(?!\w)")
    capital = small = 0
    for row in search.passages_with(folded, NAME_SAMPLE):
        body = row[4]
        for match in pattern.finditer(body):
            if match.group() != word:
                small += 1
            elif _INSIDE_SENTENCE.search(body[: match.start()].rstrip()):
                capital += 1
    return capital >= NAME_LEAST and small <= NAME_SMALL * (capital + small)


# Leading words read as an article's title (``leading_titles``): at most TITLE_WORDS of them.
TITLE_WORDS = 6
# A prompt with one of these words or phrases, typed small, tells of the writer's own day and people, not of the
# subject of an article ("Cà phê sáng nay hơi", "Bạn thân của tôi vừa", "Mùa xuân năm ấy").
_OWN_WORDS = set("tôi tao tớ mình em ta bạn mày anh chị mẹ bố ấy".split())
_OWN_PHRASES = (
    "hôm nay",
    "sáng nay",
    "trưa nay",
    "chiều nay",
    "tối nay",
    "đêm nay",
    "hôm qua",
    "đêm qua",
    "tối qua",
    "sáng mai",
    "ngày mai",
    "vừa rồi",
    "lúc nãy",
    "bây giờ",
    "dạo này",
    "năm nay",
    "năm ngoái",
    "tuần trước",
    "tuần này",
    "hôm ấy",
    "hôm đó",
)
# After a title none of these opens what is said of the subject: a pronoun or demonstrative ("Chữ viết này"), or
# a word that goes on with the name of something else ("Dạ dày của …", "Cuộc sống ở …"). "cho" opens it only as
# the first word of a verb (_VERBS_WITH_CHO).
_NOT_AFTER_TITLE = _PRONOUN_ENDS | set(
    "của ở trong tại trên dưới với và hay hoặc nhà cùng về cho từ đến tới như thì " "mà nào gì ơi à nhỉ nhé".split()
)
_VERBS_WITH_CHO = {"phép", "thấy", "rằng", "biết", "ra"}
# A leading run of words is read as the subject only when Wikipedia's own names lead to the article: its title
# or a redirect, not a short name, another name of an opening sentence or a guess at its kind.
TITLE_MATCHES = ("title", "redirect", "short article", "redirect to a short article")
# ``match`` of a subject read from the leading words (``Grounding.titled``).
LEADING_MATCHES = ("leading title", "leading name")
# The text written with such a subject's article is kept only as a copy of the passage (``kept_copy``): every
# word it adds stands there inside a run of COPY_RUN or more words in the same order (``copied_whole``), and
# the prompt's words after the subject stand there right before its first JOIN_WORDS words.
COPY_RUN = 3
JOIN_WORDS = 2


def own_day(prompt):
    """Whether the prompt holds a word or phrase of the writer's own day and people (_OWN_WORDS, _OWN_PHRASES),
    typed small."""
    words = [word.strip(_EDGE) for word in prompt.split()]
    small = [word for word in words if word and word[:1].islower()]
    text = " " + " ".join(word.lower() for word in words) + " "
    return any(word in _OWN_WORDS for word in small) or any(f" {phrase} " in text for phrase in _OWN_PHRASES)


def opens_a_statement(words):
    """Whether ``words``, those after a leading title or name, can open what is said of it: the first is typed
    small, starts with a letter, carries no mark at its edges and is none of _NOT_AFTER_TITLE ("cho" only
    before a word of _VERBS_WITH_CHO: "cho phép", "cho thấy")."""
    word = words[0] if words else ""
    if not (word[:1].isalpha() and word[:1].islower() and word.strip(_EDGE) == word):
        return False
    if word == "cho":
        return len(words) > 1 and words[1].strip(_EDGE) in _VERBS_WITH_CHO
    return word not in _NOT_AFTER_TITLE


def leading_titles(prompt):
    """[(run, whether the words after it open a statement)] for the leading runs of two to TITLE_WORDS words of
    ``prompt`` that may be an article's title, longest first: the first word starts with a capital letter or a
    digit, no word of the run carries a mark at its edge and the run is no pronoun. [] for a prompt with "là"
    (the text before it is the subject), without accents, or of the writer's own day (``own_day``)."""
    text = " ".join(prompt.split())
    words = text.split()
    if (
        len(words) < 3
        or not has_accents(text)
        or _COPULA.search(text)
        or own_day(text)
        or not (words[0][:1].isupper() or words[0][:1].isdigit())
    ):
        return []
    runs = []
    for size in range(min(TITLE_WORDS, len(words) - 1), 1, -1):
        run = words[:size]
        if all(word.strip(_EDGE) == word for word in run) and not is_pronoun(" ".join(run)):
            runs.append((" ".join(run), opens_a_statement(words[size:])))
    return runs


def _plain_words(value):
    """The words of ``value`` in lower case, without the marks at their edges."""
    return [word.strip(_EDGE).lower() for word in value.split() if word.strip(_EDGE)]


def copied_whole(text, passage):
    """Whether every word of ``text`` stands in ``passage`` inside a run of COPY_RUN or more words in the same
    order (a shorter text: as one run), marks at the edges of words and capitals aside. False for a text
    without a word."""
    new, old = _plain_words(text), _plain_words(passage)
    least = min(COPY_RUN, len(new))
    places = {}
    for place, word in enumerate(old):
        places.setdefault(word, []).append(place)
    covered = 0  # words of ``new`` before this place lie in a run
    for start, word in enumerate(new):
        if start > covered:
            return False
        run = 0
        for place in places.get(word, ()):
            size = 0
            while start + size < len(new) and place + size < len(old) and new[start + size] == old[place + size]:
                size += 1
            run = max(run, size)
        if run >= least:
            covered = max(covered, start + run)
    return bool(new) and covered == len(new)


def kept_copy(text, passage, words):
    """Whether the text added after a subject read from the leading words is kept. It is copied whole from the
    passage (``copied_whole``); it does not open with "là" - after the prompt's other words the article's
    definition would be said of something else ("Áp lực thi cử là lực ép …"); and the passage goes on from the
    prompt into it: ``words``, the prompt's words after the subject, stand in the passage right before the
    first JOIN_WORDS words of the text. Pieces of the passage after words the article does not say of its
    subject ("Rác thải điện tử đang được sử dụng như một động từ …" with the article «Rác») are not kept."""
    if not copied_whole(text, passage) or text.lstrip().lower().startswith(("là ", "là,")):
        return False
    joint, old = _plain_words(words) + _plain_words(text)[:JOIN_WORDS], _plain_words(passage)
    return any(old[place : place + len(joint)] == joint for place in range(len(old) - len(joint) + 1))


def strip_parentheses(text):
    """``text`` without parenthesized asides (pronunciations, other spellings, dates)."""
    previous = None
    while previous != text:
        previous, text = text, re.sub(r"\s*\([^()]*\)", "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return " ".join(text.split())


def accented_prompt(search, prompt, source):
    """(the prompt typed without accents as the article of its subject spells it, the subject so spelled), or
    None.

    The subject becomes the article's own name with the same letters (its title, the title without its
    parenthesis or another name its opening gives; the title for a subject found another way, the subject as
    typed for a short name). "<subject> la" becomes "<name> là"; words after "la" count only when the
    article's defining sentence goes on with the same letters, and are spelled as it spells them ("Ho Chi Minh
    la mot nha" gives "Hồ Chí Minh là một nhà"). Without "la" ("Ha Noi nam"), the first sentence of the
    article (its stored paragraphs, then its body) that opens with the name and goes on with the same letters
    gives the spelling ("Hà Nội nằm")."""
    from inference.passage_choice import LATER_PASSAGES, base_name, definition_rest, sentences

    text = " ".join(prompt.split())
    subject = source["subject"]
    if has_accents(text) or not text.startswith(subject):
        return None
    folded, base = normalize(subject), base_name(source["title"])
    name = next(
        (name for name, _ in article_names(source["title"], source["excerpt"])[0] if normalize(name) == folded),
        subject if source.get("match") == "short name" else base,
    )
    rest = text[len(subject) :]
    match = _COPULA_FOLDED.match(rest)
    if match:
        after = normalize(rest[match.end() :])
        if not after:
            return name + " là", name
        first = sentences(source["excerpt"])[:1]
        defined = definition_rest(base, first[0])[1] if first else None
        if defined is None:
            return None
        for found in re.finditer(r"\w+", defined):
            if normalize(defined[: found.end()]) == after:
                return name + " là" + defined[: found.end()], name
        return None
    after = normalize(rest)
    if not after:
        return None
    bodies = [source["excerpt"], *search.later_passages(source["article_id"], LATER_PASSAGES)]
    rows = [strip_parentheses(part) for body in bodies for part in sentences(body)]
    rows += [sentence for _, sentence in getattr(search, "deep_sentences", lambda article_id: [])(source["article_id"])]
    own = sorted({normalize(n): n for n in (name, base)}.items(), key=lambda item: -len(item[0]))
    for sentence in rows:
        for key, spelled in own:
            if not normalize(sentence).startswith(key + " " + after + " "):
                continue
            ends = [found.end() for found in re.finditer(r"\w+", sentence)]
            start = next((end for end in ends if normalize(sentence[:end]) == key), None)
            stop = next((end for end in ends if normalize(sentence[:end]) == key + " " + after), None)
            if start is not None and stop is not None:
                return spelled + sentence[start:stop], spelled
    return None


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
    return (
        config.context_length - 1 - len(tokenizer.encode(prompt, add_special_tokens=False).ids) - config.max_new_tokens
    )


class Grounding:
    def __init__(self, index=DEFAULT_INDEX, *, clean=False, search=None, sentences=True, words=False, titles=False):
        self.search = search if search is not None else ReferenceSearch(index)
        self.clean = clean
        # One sentence as the passage when it opens with the prompt's own words (inference.passage_choice);
        # needs a search that can read an article's later paragraphs and find a run of words.
        self.sentences = sentences and hasattr(self.search, "passages_with")
        # A subject followed by words before "là" ("Hà Nội hiện là", worded_subject). A lone word is checked
        # against the index, which needs a search that can find a run of words.
        self.words = words and hasattr(self.search, "passages_with")
        # A subject read from the leading words of a prompt without "là" that no other rule gives a passage
        # (``titled``); what is written with its article is kept only as a copy of the article (``complete``).
        self.titles = titles and hasattr(self.search, "passages_with")
        self._worded = (None, None)
        self.info = {
            "index_sha256": self.search.meta["database_sha256"],
            "corpus_date": self.search.meta.get("corpus_date"),
            "separator": SEPARATOR,
            "strip_parentheses": clean,
            "sentence_passage": self.sentences,
            "words_before_copula": self.words,
            "leading_titles": self.titles,
            "body_sentences": getattr(self.search, "deep", None) is not None,
        }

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
        return self.worded(prompt)

    def worded(self, prompt):
        """The article of the subject that is left without the words before "là" (``worded_subject``), with
        ``read_as``: the prompt without those words. None without such a subject or article, and for an article
        whose title is not written as the subject unless the subject is typed as a name (``written_as_name``)."""
        if not self.words:
            return None
        memo = self._worded
        if memo[0] != prompt:
            memo = self._worded = (prompt, self._worded_source(prompt))
        return memo[1]

    def _worded_source(self, prompt):
        parsed = worded_subject(prompt)
        found = self.search.article(parsed[0], accented=True) if parsed is not None else None
        if found is None:
            return None
        subject, title = parsed[0], found["title"]
        if found.get("match") != "title" or (title[:1].lower(), title[1:]) != (subject[:1].lower(), subject[1:]):
            words = subject.split()
            if not (words[-1][:1].isupper() or words[-1][:1].isdigit()) or (
                len(words) == 1 and not written_as_name(self.search, subject)
            ):
                return None
        return {**found, "subject": subject, "read_as": parsed[1]}

    def titled(self, prompt):
        """The article a prompt without "là" opens with the title of ("Cá voi xanh có thể"): the longest of
        ``leading_titles`` that a title or a redirect leads to (TITLE_MATCHES), when the words after it open a
        statement - after other words the title is part of a longer name ("Dạ dày của …") and nothing is read.
        Or the article of its one leading capitalized word, when the index writes that word as a name
        (``written_as_name``; "Fansipan thuộc"). Else None. ``match`` of the record is "leading title" or
        "leading name". What is written with such an article is kept only as a copy of it (``complete``)."""
        if not self.titles:
            return None
        for run, opens in leading_titles(prompt):
            article = self.search.article(run, accented=True)
            if article is not None and article["match"] in TITLE_MATCHES:
                if not opens:
                    return None
                return {**article, "subject": run, "match": "leading title", "found_by": article["match"]}
        words = " ".join(prompt.split()).split()
        if len(words) < 2 or subject_candidates(prompt) or not has_accents(prompt) or own_day(prompt):
            return None
        word = words[0]
        if (
            not word[:1].isupper()
            or word.strip(_EDGE) != word
            or is_pronoun(word)
            or word.lower() in _NOT_A_LONE_SUBJECT
            or not opens_a_statement(words[1:])
            or _COPULA.search(" ".join(words))
            or not written_as_name(self.search, word)
        ):
            return None
        article = self.search.article(word, accented=True)
        if article is None:
            return None
        return {**article, "subject": word, "match": "leading name", "found_by": article["match"]}

    def context(self, prompt, tokenizer, budget):
        """(context text ending in the separator, source record), or (None, None) without a passage."""
        # Two tokens of slack: the passage and the separator are encoded together.
        room = budget - len(tokenizer.encode(SEPARATOR, add_special_tokens=False).ids) - 2
        source = self.source(prompt)
        if source is None:
            found = self.lone(prompt, tokenizer, room)
            if found is None:
                found = self.stored(prompt, tokenizer, room)
                if found[1] is None:
                    source = self.titled(prompt)
            if source is None:
                return found
        text = strip_parentheses(source["excerpt"]) if self.clean else source["excerpt"]
        passage = fit_passage(text, tokenizer, room)
        if passage is None:
            return None, None
        record = {key: source[key] for key in ("subject", "article_id", "title", "url")}
        record["match"] = source.get("match")  # how the name was found: "title", "short name", …
        if "found_by" in source:  # a subject read from the leading words: how its article was found
            record["found_by"] = source["found_by"]
        spelled = None
        if self.sentences and "read_as" not in source and not has_accents(prompt):
            # Typed without accents: the passage is chosen for the prompt as the article spells it.
            found = accented_prompt(self.search, prompt, source)
            if found is not None and found[0] != " ".join(prompt.split()):
                spelled, source = found[0], {**source, "subject": found[1]}
        asked = spelled if spelled is not None else prompt
        if self.sentences:
            from inference.passage_choice import article_sentence, own_sentence

            found = None
            if "read_as" in source:  # words before "là": a sentence of the article that opens as the prompt does
                found = own_sentence(self.search, source, asked, tokenizer, room)
            if found is None:
                # After words before "là" ("Bóng đá cũng là") a sentence from the body mostly adds to what came
                # before it; the stored paragraphs and the opening stay the only sources.
                found = article_sentence(
                    self.search, source, asked, passage, tokenizer, room, beyond="read_as" not in source
                )
            if found is not None:
                if spelled is not None:
                    record["read_as"] = spelled
                return self._sentence(record, found)
        if "read_as" in source:
            from inference.passage_choice import opening_answers

            if not opening_answers(source, prompt, passage):
                record["read_as"] = source["read_as"]
        elif spelled is not None:
            record["read_as"] = spelled
        return passage + SEPARATOR, {**record, "passage": passage}

    @staticmethod
    def _sentence(record, found):
        """(context, record) for one sentence as the passage. A sentence of another article than the subject's
        (``passage_choice.related_sentence``) is recorded under that article; ``subject_article`` keeps the
        subject's own."""
        sentence, note = found
        other = note.get("other")
        if other is not None:
            record = {**record, **other, "subject_article": {key: record[key] for key in ("article_id", "title")}}
        return sentence + SEPARATOR, {**record, "passage": sentence, "sentence": note}

    def lone(self, prompt, tokenizer, room):
        """(context, record) for a prompt that opens with one capitalized word followed by other words than
        "là" ("Paris có"), when the index writes the word as a name (``written_as_name``), the word has an
        article and the article gives a sentence that goes on with those words; else None."""
        words = prompt.split()
        if not (self.sentences and self.words) or len(words) < 2 or subject_candidates(prompt):
            return None
        word = words[0].strip(_EDGE)
        if (
            not word[:1].isupper()
            or word != words[0]
            or is_pronoun(word)
            or word.lower() in _NOT_A_LONE_SUBJECT
            or _COPULA.search(" ".join(words))
            or not written_as_name(self.search, word)
        ):
            return None
        found = self.search.article(word, accented=has_accents(prompt))
        if found is None:
            return None
        from inference.passage_choice import lone_sentence

        got = lone_sentence(self.search, found, prompt, tokenizer, room)
        if got is None:
            return None
        record = {
            "subject": word,
            **{key: found[key] for key in ("article_id", "title", "url")},
            "match": found.get("match"),
        }
        return self._sentence(record, got)

    def stored(self, prompt, tokenizer, room):
        """(context, record) with a stored sentence that opens with the prompt's own words, for a prompt
        without an article; (None, None) when there is none or the prompt names a subject the index knows."""
        if not self.sentences:
            return None, None
        from inference.passage_choice import declined, stored_sentence

        if declined(self.search, subject_candidates(prompt), has_accents(prompt)):
            return None, None
        found = stored_sentence(self.search, prompt, tokenizer, room)
        if found is None:
            return None, None
        sentence, record = found
        return sentence + SEPARATOR, {
            **record,
            "passage": sentence,
            "sentence": {"place": record.pop("place"), "sentence": record.pop("sentence")},
        }

    def shared_name(self, subjects):
        """{"name", "titles"} for the first of ``subjects`` that two or more articles are titled with
        (``ReferenceSearch.namesakes``), or None. Wikipedia has pages for such a name; the lookup settled on
        none of them."""
        namesakes = getattr(self.search, "namesakes", None)
        for name in subjects if namesakes is not None else ():
            titles = namesakes(name)
            if titles:
                return {"name": name, "titles": titles}
        return None

    def complete(self, engine, prompt, config, *, cancel_event=None):
        """``engine.complete`` with the subject's passage as context; ``result["grounding"]`` lists the names
        looked up and the article used, if any, and without an article the pages a name is shared by
        (``shared_name``). A prompt that gets no passage is written by beam search (``free_settings``).

        A subject read from the leading words of the prompt (``titled``) is a guess: its text is kept only
        as a copy of the passage that goes on from the prompt's own words (``kept_copy``). Otherwise the
        prompt is written again as one without a passage, and ``leading_title_declined`` names the article
        that was tried."""
        context, source = self.context(prompt, engine.tokenizer, generation_budget(engine.tokenizer, prompt, config))

        def write(context, source):
            settings = sentence_settings(config) if source is not None and "sentence" in source else config
            asked = prompt
            if source is not None and "read_as" in source:
                asked = source["read_as"] + prompt[len(prompt.rstrip()) :]
            if context is None:
                settings = free_settings(config)
            result = engine.complete(asked, settings, cancel_event=cancel_event, context=context)
            if asked != prompt:
                # The model read the prompt in another spelling or without the words before "là"; the text goes
                # on from the prompt as typed.
                shown = engine.tokenizer.decode(engine.tokenizer.encode(prompt, add_special_tokens=False).ids)
                result.update(prompt=prompt, normalized_prompt=shown, text=shown + result["continuation"])
            return result

        result = write(context, source)
        declined = None
        if source is not None and source.get("match") in LEADING_MATCHES and result.get("stop") != "cancelled":
            after = " ".join(prompt.split()[len(source["subject"].split()) :])
            if not kept_copy(result["continuation"], source["passage"], after):
                declined = {key: source.get(key) for key in ("subject", "article_id", "title", "match", "found_by")}
                source = None
                result = write(None, None)
        subjects = subject_candidates(prompt)
        if source is not None and source.get("subject") not in (None, *subjects):
            subjects.append(source["subject"])  # the subject without the words before "là", or the leading words
        result["grounding"] = {**self.info, "subjects": subjects, "source": source}
        if declined is not None:
            result["grounding"]["leading_title_declined"] = declined
        shared = self.shared_name(subjects) if source is None else None
        if shared is not None:
            result["grounding"]["shared_name"] = shared
        return result

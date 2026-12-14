"""Offline source retrieval. Returned prose is quoted evidence, never invented answers."""

import hashlib
from contextlib import closing
import gc
import json
from pathlib import Path
import re
import sqlite3
import threading
import unicodedata
from urllib.parse import quote

STOP = set(
    "la gi cua co va cac mot nhung cho o duoc nay do hay nhu ve voi thi ai bao nhieu the nao tai sao toi ban hay cho biet xin hoi".split()
)
CURRENT = ("hom nay", "hien nay", "moi nhat", "bay gio", "truc tiep", "du bao thoi tiet", "gia bitcoin", "ty gia")


class _Folded(dict):
    """Each character casefolded, "đ" as "d", without combining marks; filled as characters are met."""

    def __missing__(self, code):
        text = unicodedata.normalize("NFD", chr(code).casefold().replace("đ", "d"))
        self[code] = value = "".join(c for c in text if not unicodedata.combining(c))
        return value


_FOLDED = _Folded()
_WORD = re.compile(r"[a-z0-9]+")


def normalize(text):
    """Lowercase ASCII words of ``text`` without accents ("Đà Nẵng!" gives "da nang"). Folding character by
    character equals folding the whole text: casefold and NFD act on each character, and the marks that
    canonical reordering moves are all dropped."""
    return " ".join(_WORD.findall(text.translate(_FOLDED)))


def terms(text):
    return list(dict.fromkeys(t for t in normalize(text).split() if t not in STOP and len(t) > 1))[:24]


def introduction_aliases(text):
    prefix = re.split(r'\(|,| là ', text.casefold(), maxsplit=1)[0]
    parts = re.split(r'\s+(?:hay|hoặc|còn gọi là)\s+', prefix)
    return {normalize(part.strip()) for part in parts if 1 < len(part.strip()) <= 100} if len(parts) > 1 else set()


def written(text):
    """``text`` as typed, for comparison: NFC, single spaces, case ignored, accents kept."""
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def has_accents(text):
    return "đ" in text.casefold() or any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", text))


_NAME_MARKERS = re.compile(
    r"(?<!\w)(?:hay còn được gọi là|hay còn gọi là|còn được gọi là|còn gọi là|thường được gọi là|thường gọi là|"
    r"được gọi là|gọi tắt là|ngắn gọn là|tên gọi khác là|tên khác là|tên đầy đủ là|tên chính thức là|"
    r"viết tắt là|tức là|hay|hoặc)(?!\w)"
)
_INNER_NAMES = re.compile(r"(tiếng [^:;()]{1,25}?:|viết tắt:?|tên khác:?)\s*([^:;]+)")
_PART_EDGE = " \t,;:.-–—\"'“”‘’«»"


def _name(part, *, capital_first):
    part = part.strip(_PART_EDGE)
    words = part.split()
    if not (1 < len(part) <= 60 and 0 < len(words) <= 6):
        return None
    return (
        part
        if (part[:1].isupper() or part[:1].isdigit() if capital_first else any(word[:1].isupper() for word in words))
        else None
    )


# Single words that open a sentence about something already named: pronouns, "Cha" (father), "Tuy" (though).
_SENTENCE_WORDS = {"anh", "cha", "con", "cho", "tuy", "sau", "khi", "theo", "trong", "nay", "nhung", "neu"}


def _sentence_word(text):
    """Whether the subject ``text`` of an opening sentence is one common word that begins a sentence about
    something already named ("Đây", "Ông", "Nguyên" as in "nguyên là", "was originally"): a single Vietnamese
    syllable, not a name such as "Luftwaffe" or "BTU". Subjects of several words are left alone."""
    words = text.split()
    return len(words) == 1 and ((has_accents(text) and len(text) <= 7) or text.casefold() in _SENTENCE_WORDS)


def head_names(text, *, translations=True, title=None):
    """Other names an article's opening sentence gives its subject.

    Before the first "là", outside parentheses: the name each of "hay", "hoặc", "còn gọi là", "gọi tắt là",
    "ngắn gọn là" and the like introduces, up to the next comma ("Thành phố Hồ Chí Minh (viết tắt TP.HCM) hay
    Sài Gòn, là" gives "Sài Gòn"; "Hoa Kỳ … hoặc ngắn gọn là Mỹ là" gives "Mỹ"). Places in a clause such as
    "sinh tại Cáp Nhĩ Tân, Trung Quốc, là" are not names of the subject. Inside parentheses: capitalized
    names after "tiếng Anh:" or another language, "viết tắt" or "tên khác" ("TP.HCM", "Bangkok"); names after
    "tiếng …:" only with ``translations`` (they translate a common noun: "Vương tước (tiếng Anh: King)"). A
    word just before another colon labels the next name, not the subject ("tiếng Nhật: トゥワイス, Hepburn:
    Tuwaisu" gives no "Hepburn"). With ``title``, a sentence whose subject (the text before the first comma,
    marker or "là") is one common word (``_sentence_word``) sharing nothing with the title gives no names: the
    passage may begin mid-text ("Nguyên là một quan nhỏ", "was originally a minor official", in the article
    "Khương Duy"; "Đây là danh sách")."""
    sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0][:400]
    names = []
    for inner in re.findall(r"\(([^()]*)\)", sentence):
        for found in _INNER_NAMES.finditer(inner):
            if found.group(1).startswith("tiếng") and not translations:
                continue
            parts = re.split(r",|(?<!\w)(?:hoặc|hay)(?!\w)", found.group(2))
            if inner[found.end() : found.end() + 1] == ":":
                parts = parts[:-1]
            for part in parts:
                if name := _name(part, capital_first=True):
                    names.append(name)
    previous = None
    while previous != sentence:
        previous, sentence = sentence, re.sub(r"\([^()]*\)", " ", sentence)
    copula = re.search(r"(?<!\w)là(?!\w)", _NAME_MARKERS.sub(lambda m: "|" * len(m.group()), sentence))
    if title is not None and normalize(title):
        lead = re.split(
            r"[,;]", _NAME_MARKERS.split(sentence[: copula.start()] if copula else sentence, maxsplit=1)[0]
        )[0].strip()
        if _sentence_word(lead) and not set(normalize(lead).split()) & set(normalize(title).split()):
            return []
    if copula:
        head = sentence[: copula.start()]
        if name := _name(re.split(r"[,;]", _NAME_MARKERS.split(head, maxsplit=1)[0])[0], capital_first=False):
            names.append(name)
        for marker in _NAME_MARKERS.finditer(head):
            following = _NAME_MARKERS.split(head[marker.end() :], maxsplit=1)[0]
            if name := _name(re.split(r"[,;]", following)[0], capital_first=False):
                names.append(name)
    return list(dict.fromkeys(names))


PARTICLES = {
    "van",
    "von",
    "de",
    "da",
    "di",
    "du",
    "del",
    "della",
    "der",
    "den",
    "la",
    "le",
    "bin",
    "ibn",
    "al",
    "y",
    "e",
    "dos",
    "das",
    "do",
}


def proper_name(name):
    """Whether ``name`` is written like a person's or place's name ("Lionel Messi", "Ludwig van Beethoven"),
    not like a common noun ("Vương tước") or a description ("Huân chương Lenin")."""
    return all(word[:1].isupper() or word[:1].isdigit() or word in PARTICLES for word in name.split())


DISAMBIGUATION = "(định hướng)"  # such pages list other articles; they describe no subject
_PARENTHESIS_END = re.compile(r"\s*\([^()]*\)$")


def name_keys(name):
    """(``name`` as typed, ``name`` without accents): how a typed name is compared with an article's names."""
    return written(name), normalize(name)


def article_names(title, body, keys=name_keys):
    """The names an article answers to, as [(name, kind)], and the keys (``name_keys``) given only by its names
    written in capitals. Kinds: "title" (the whole title), "base" (the title without a trailing parenthesis,
    "Messi" for "Messi (phim 2014)") and "alias" (another name its opening sentence gives, ``head_names``;
    translations only for a title written like a proper name)."""
    base = _PARENTHESIS_END.sub("", title).strip()
    typed_title = keys(title)[0]
    # "London" is not another name of "London, Ontario".
    aliases = [
        name
        for name in head_names(body, translations=proper_name(base), title=base)
        if not typed_title.startswith(keys(name)[0] + ",")
    ]
    names = [(title, "title"), (base, "base"), *((name, "alias") for name in aliases)]
    upper = {key for name, _ in names if name.isupper() for key in keys(name)}
    plain = {key for name, _ in names if not name.isupper() for key in keys(name)}
    return names, upper - plain


class NameIndex:
    """Every article's names (``article_names``), read once from the index, for ``ReferenceSearch.lookup``.

    ``written`` and ``folded`` map a name (as typed, or without accents) to {article_id: kind}. ``last`` and
    ``last_folded`` map the last one or two words of a title written like a proper name to its articles.
    ``acronyms`` maps an article to the keys only its names in capitals give ("ALI (ban nhạc)"); those match
    only a name typed in capitals, so "Ali" does not find the band. ``titles`` maps an article to its title."""

    RANK = {"title": 0, "base": 1, "alias": 2}

    def __init__(self, connection):
        self.written, self.folded, self.last, self.last_folded = {}, {}, {}, {}
        self.titles, self.acronyms = {}, {}
        seen = {}

        def keys(name):  # name_keys, computed once per distinct name
            if name not in seen:
                seen[name] = name_keys(name)
            return seen[name]

        for article_id, title, body in connection.execute(
            'SELECT a.article_id,p.title,p.body FROM articles a JOIN passages p ON p.rowid=a.first_passage'
        ):
            if title.endswith(DISAMBIGUATION):
                continue
            self.titles[article_id] = title
            names, acronyms = article_names(title, body, keys)
            if acronyms:
                self.acronyms[article_id] = acronyms
            for name, kind in names:
                for table, key in zip((self.written, self.folded), keys(name)):
                    entry = table.get(key)
                    if entry is None:
                        entry = table[key] = {}
                    if self.RANK[kind] < self.RANK.get(entry.get(article_id), 9):
                        entry[article_id] = kind
            base = names[1][0]
            # Not "Huân chương Lenin" or "Các cuộc chiến tranh của Napoléon".
            if not proper_name(base):
                continue
            words = base.split()
            for k in (1, 2):
                if len(words) > k:
                    typed, folded = keys(" ".join(words[-k:]))
                    self.last.setdefault(typed, set()).add(article_id)
                    self.last_folded.setdefault(folded, set()).add(article_id)


SHORT_MATCHES = ("short article", "redirect to a short article")


def title_openers(titles):
    """How many of ``titles`` written like proper names of two or more words open with each word ("Erich" opens
    "Erich von Manstein" and "Erich Honecker"): a word that opens several is a given name, not a subject."""
    counts = {}
    for title in titles:
        base = _PARENTHESIS_END.sub("", title).strip()
        words = base.split()
        if len(words) >= 2 and proper_name(base):
            key = written(words[0].strip(",."))
            counts[key] = counts.get(key, 0) + 1
    return counts


class NameStore:
    """Names the index's own articles do not answer (``names.sqlite`` beside the index, built by
    scripts/build_name_store.py): Wikipedia's redirects ("Bác Hồ" to Hồ Chí Minh) and the opening of articles
    the index leaves out as too short.

    A typed name is compared with the redirects as it stands, then with case ignored, then (only in text
    typed without accents) with accents ignored. With case ignored, a name typed only in capitals meets only
    redirects written only in capitals, and the other way round ("Nam" is not "NAM"). Redirects that differ
    only in case or accents and lead to different places decide nothing.

    A short article answers the name it is titled with (case ignored, accents kept, capitals as above) or a
    name that redirects to it. A name of one word is asked only when a short article can safely answer it: it
    has at least MIN_LETTERS letters ("Ia", "Pat" are syllables and short forms with many meanings), is not
    written only in capitals ("GMM": an abbreviation) and does not open GIVEN_TITLES or more of the index's
    titles written like proper names ("Erich": a given name)."""

    MIN_LETTERS = 4
    GIVEN_TITLES = 3

    def __init__(self, database):
        self.database = Path(database)

    def connect(self):
        return closing(sqlite3.connect("file:" + quote(self.database.as_posix(), safe="/:") + "?mode=ro", uri=True))

    def redirect(self, name, *, accented):
        """(article id, whether the redirect leads to a section of the article) for ``name``, or None when the
        redirects do not lead to exactly one place."""
        clean = " ".join(name.split())
        typed, folded = name_keys(name)
        capitals = clean.isupper()
        with self.connect() as connection:
            rows = connection.execute("SELECT target,section FROM redirects WHERE source=?", (clean,)).fetchall()
            if not rows:
                rows = connection.execute(
                    "SELECT DISTINCT target,section FROM redirects WHERE written=? AND " "capitals=? LIMIT 2",
                    (typed, capitals),
                ).fetchall()
            if not rows and not accented:
                rows = connection.execute(
                    "SELECT DISTINCT target,section FROM redirects WHERE folded=? AND " "capitals=? LIMIT 2",
                    (folded, capitals),
                ).fetchall()
        return (rows[0][0], bool(rows[0][1])) if len(rows) == 1 else None

    def refused(self, name):
        """Why a name of one word is not asked of the short articles ("short", "capitals", "given name"), or
        None."""
        if len(name.split()) != 1:
            return None
        if sum(c.isalpha() for c in name) < self.MIN_LETTERS:
            return "short"
        if name.isupper():
            return "capitals"
        with self.connect() as connection:
            row = connection.execute("SELECT titles FROM openers WHERE written=?", (written(name),)).fetchone()
        return "given name" if row is not None and row[0] >= self.GIVEN_TITLES else None

    def short(self, name):
        """(article id, how it was found) of the short article that answers ``name``, or (None, None)."""
        if self.refused(name) is not None:
            return None, None
        clean = " ".join(name.split())
        with self.connect() as connection:
            found = connection.execute(
                "SELECT article_id FROM short WHERE written=? AND capitals=? LIMIT 2",
                (name_keys(name)[0], clean.isupper()),
            ).fetchall()
        if len(found) == 1:
            return found[0][0], "short article"
        if found:
            return None, None
        target = self.redirect(name, accented=True)
        if target is not None and not target[1] and self.article(target[0]) is not None:
            return target[0], "redirect to a short article"
        return None, None

    def article(self, article_id):
        """(title, url, opening) of a short article, or None."""
        with self.connect() as connection:
            return connection.execute("SELECT title,url,body FROM short WHERE article_id=?", (article_id,)).fetchone()


class DeepStore:
    """What the index does not hold about its articles (``deep.sqlite`` beside the index): sentences from the
    body of an article that open with the article's own name, the length of every page, and the pages that a
    name shared by several of them may mean (a title "Name (…)" or "Name, place", or a line of the name's
    disambiguation page), longest first."""

    def __init__(self, database):
        self.database = Path(database)

    def connect(self):
        return closing(sqlite3.connect("file:" + quote(self.database.as_posix(), safe="/:") + "?mode=ro", uri=True))

    def sentences(self, article_id):
        """[(kind, sentence)] in the order of the article. Kind "name": the sentence opens with the title, the
        title without its parenthesis or another name the opening gives; "short": with the last word of a
        title written like a proper name ("Einstein sinh ra …")."""
        with self.connect() as connection:
            return connection.execute(
                "SELECT kind,sentence FROM deep WHERE article_id=? ORDER BY place", (article_id,)
            ).fetchall()

    def length(self, article_id):
        """Characters of the page's whole text; 0 for a page the store does not know."""
        with self.connect() as connection:
            row = connection.execute("SELECT characters FROM lengths WHERE article_id=?", (article_id,)).fetchone()
        return row[0] if row else 0

    def senses(self, name):
        """[(article_id, title, characters, how)] for the pages ``name`` may mean, longest first."""
        with self.connect() as connection:
            return connection.execute(
                "SELECT article_id,title,characters,how FROM senses WHERE written=? " "ORDER BY rank", (written(name),)
            ).fetchall()


# Words for a kind of place that may be typed before its name ("Thành phố Hà Nội", "Tỉnh Nghệ An").
KIND_WORDS = (
    "thành phố",
    "thị trấn",
    "thị xã",
    "quần đảo",
    "tỉnh",
    "huyện",
    "quận",
    "xã",
    "phường",
    "sông",
    "núi",
    "hồ",
    "đảo",
    "vịnh",
    "biển",
    "nước",
    "bang",
    "làng",
)
_DEFINING = re.compile(r"(?<!\w)là(?!\w)")


def kind_and_name(name):
    """(kind, the rest) when ``name`` opens with a word of KIND_WORDS followed by a name that starts with a
    capital letter or a digit; else None."""
    clean = " ".join(name.split())
    low = clean.casefold()
    for kind in KIND_WORDS:
        if low.startswith(kind + " "):
            rest = clean[len(kind) + 1 :]
            if rest[:1].isupper() or rest[:1].isdigit():
                return kind, rest
    return None


def defined_as(body, kind, *, words=12):
    """Whether the opening sentence of ``body`` names ``kind`` among the first ``words`` words after its first
    "là" outside parentheses ("Hà Nội là thủ đô, thành phố trực thuộc trung ương …" for "thành phố")."""
    sentence = re.split(r"(?<=[.!?])\s", body.strip(), maxsplit=1)[0]
    previous = None
    while previous != sentence:
        previous, sentence = sentence, re.sub(r"\([^()]*\)", " ", sentence)
    match = _DEFINING.search(sentence)
    if match is None:
        return False
    after = " ".join(re.findall(r"\w+", sentence[match.end() :].casefold())[:words])
    return re.search(r"(?<!\w)" + re.escape(kind) + r"(?!\w)", after) is not None


MEANING_MATCHES = ("best-known meaning", "kind before the name")


class ReferenceSearch:
    # Several articles for one name: the best known wins when it is mentioned at least RATIO times as often as
    # the next and at least LEAST times. A short name ("Messi") is tried only when at most SHORT_CANDIDATES
    # titles end in it. A lone candidate must also be mentioned LEAST times when it is a short-name match or
    # when more than SHORT_CANDIDATES titles end in the name ("Huy", "King": many people share it).
    RATIO = 3
    LEAST = 10
    SHORT_CANDIDATES = 30
    MENTION_LIMIT = 50000
    # A name that several pages share and no article answers: the longest of the pages it may mean
    # (``DeepStore.senses``) is taken when it bears the name itself ("Python (ngôn ngữ lập trình)" for "Python"),
    # the index holds it, and its text has at least SENSE_LEAST characters and SENSE_RATIO times as many as the
    # next page's: one long article among stubs. On names with two long pages the longer was the wrong one too
    # often (the writer Sơn Nam against the old province), so those are left without an article.
    # The rule is off (SHARED_NAMES): on 34 names kept apart, two readers called the page chosen the usual
    # meaning for 16 and plainly another meaning for 10 (the long article on a class of ships or an album
    # against the short one on the number, the school subject, the film).
    SENSE_LEAST = 20000
    SENSE_RATIO = 5
    SHARED_NAMES = False

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.meta = json.loads((self.folder / "index.json").read_text(encoding="utf-8"))
        if self.meta.get("format") != "mini-gpt-reference-v3":
            raise ValueError("Unsupported reference index")
        self.database = self.folder / "knowledge.sqlite"
        with self.database.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != self.meta["database_sha256"]:
            raise ValueError("Reference index checksum mismatch")
        self._names = None
        self._names_lock = threading.Lock()
        self._mentions = {}
        # Redirects and short articles, when the index has them (scripts/build_name_store.py).
        self.store = None
        names = self.meta.get("names")
        if names is not None:
            if Path(names["file"]).name != names["file"]:
                raise ValueError("Unsupported name store path")
            store = self.folder / names["file"]
            with store.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != names["sha256"]:
                raise ValueError("Name store checksum mismatch")
            self.store = NameStore(store)
        # Sentences from the body of the articles and the meanings of shared names, when the index has them.
        self.deep = None
        deep = self.meta.get("deep")
        if deep is not None:
            if Path(deep["file"]).name != deep["file"]:
                raise ValueError("Unsupported deep store path")
            store = self.folder / deep["file"]
            with store.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != deep["sha256"]:
                raise ValueError("Deep store checksum mismatch")
            self.deep = DeepStore(store)

    def connect(self):
        return closing(sqlite3.connect("file:" + quote(self.database.as_posix(), safe="/:") + "?mode=ro", uri=True))

    def names(self):
        """The name table (``NameIndex``), built on first use from every article: about 7 seconds on a CPU."""
        with self._names_lock:
            if self._names is None:
                # Millions of small containers and no reference cycles: the cyclic garbage collector would
                # scan them again and again while they are added (about 21 seconds instead of 7).
                enabled = gc.isenabled()
                gc.disable()
                try:
                    with self.connect() as connection:
                        self._names = NameIndex(connection)
                finally:
                    if enabled:
                        gc.enable()
        return self._names

    def first_passage(self, article_id):
        """(title, url, opening passage) of an article."""
        with self.connect() as connection:
            return connection.execute(
                'SELECT p.title,p.url,p.body FROM articles a JOIN passages p '
                'ON p.rowid=a.first_passage WHERE a.article_id=?',
                (article_id,),
            ).fetchone()

    def later_passages(self, article_id, count):
        """The stored paragraphs of an article after its first, at most ``count`` (its rows follow one another)."""
        with self.connect() as connection:
            row = connection.execute("SELECT first_passage FROM articles WHERE article_id=?", (article_id,)).fetchone()
            if row is None:
                return []
            found = connection.execute(
                "SELECT article_id,body FROM passages WHERE rowid>? AND rowid<=? ORDER BY rowid",
                (row[0], row[0] + count),
            ).fetchall()
        bodies = []
        for owner, body in found:
            if owner != article_id:
                break
            bodies.append(body)
        return bodies

    def deep_sentences(self, article_id):
        """[(kind, sentence)] from the body of an article (``DeepStore.sentences``); empty without a deep store."""
        return self.deep.sentences(article_id) if self.deep is not None else []

    def page_length(self, article_id):
        """Characters of an article's whole text (``DeepStore.length``); None without a deep store."""
        return self.deep.length(article_id) if self.deep is not None else None

    def meaning(self, name):
        """The article a name shared by several pages most likely means, or None: the longest of the pages
        (``DeepStore.senses``), when its title is the name with a parenthesis, the index holds it and it is
        long among short ones (SENSE_LEAST, SENSE_RATIO)."""
        if self.deep is None:
            return None
        senses = self.deep.senses(name)
        if (
            len(senses) < 2
            or senses[0][2] < self.SENSE_LEAST
            or senses[0][2] < self.SENSE_RATIO * senses[1][2]
            or written(_PARENTHESIS_END.sub("", senses[0][1])) != written(name)
        ):
            return None
        return senses[0][0] if self.held(senses[0][0]) else None

    def namesakes(self, name, limit=2):
        """Titles of the articles titled ``name`` once a closing parenthesis is left out ("Python (ngôn ngữ lập
        trình)" and "Python (thần thoại)" for "Python"), the longest page first with a deep store, at most
        ``limit`` of them; [] unless there are two or more. Such a name has pages, though ``lookup`` may settle
        on none of them."""
        index = self.names()
        found = [
            article_id
            for article_id, kind in index.written.get(name_keys(name)[0], {}).items()
            if kind in ("title", "base")
        ]
        if len(found) < 2:
            return []
        found.sort(key=lambda article_id: (-(self.page_length(article_id) or 0), index.titles[article_id]))
        return [index.titles[article_id] for article_id in found[:limit]]

    def kinded(self, name):
        """The article of a name typed after a word for its kind ("Thành phố Hà Nội"), or None: the article
        titled "<name> (<kind>)", else the article of the name alone (a title or a redirect) when its opening
        sentence says it is of that kind (``defined_as``)."""
        parsed = kind_and_name(name)
        if parsed is None:
            return None
        kind, rest = parsed
        found = self.exact_title(f"{rest} ({kind})")
        if found is not None:
            return found
        found = self.exact_title(rest)
        if found is None and self.store is not None:
            target = self.store.redirect(rest, accented=True)
            if target is not None and not target[1] and self.held(target[0]):
                found = target[0]
        if found is None:
            return None
        return found if defined_as(self.first_passage(found)[2], kind) else None

    def passages_with(self, phrase, limit):
        """[(row, article_id, title, url, paragraph, first row of its article)] for at most ``limit`` stored
        paragraphs that hold the accentless words ``phrase`` one after another."""
        with self.connect() as connection:
            return connection.execute(
                "SELECT p.rowid,p.article_id,p.title,p.url,p.body,a.first_passage FROM passages p "
                "JOIN articles a ON a.article_id=p.article_id WHERE passages MATCH ? LIMIT ?",
                ('body_terms : "' + phrase + '"', limit),
            ).fetchall()

    def known_name(self, name, *, accented=None):
        """Whether the index knows ``name`` as a name of some article - a title, a title without its
        parenthesis, another name an opening sentence gives, the last words of a proper name, a redirect or a
        short article - whether or not ``article`` settles on one of them (a name several articles share)."""
        typed, folded = name_keys(name)
        if not folded:
            return False
        index = self.names()
        accented = has_accents(name) if accented is None else accented
        words = name.split()
        short = len(words) <= 2 and all(word[:1].isupper() for word in words)
        if (
            typed in index.written
            or (not accented and folded in index.folded)
            or (short and (typed in index.last if accented else folded in index.last_folded))
        ):
            return True
        if self.store is None:
            return False
        with self.store.connect() as store:
            return bool(
                store.execute("SELECT 1 FROM redirects WHERE written=? LIMIT 1", (typed,)).fetchone()
                or store.execute("SELECT 1 FROM short WHERE written=? LIMIT 1", (typed,)).fetchone()
            )

    def exact_title(self, name):
        """The one article titled exactly ``name``, as ``lookup`` finds it, without building the name table; None
        if there is not exactly one. Titles written like ``name`` have its words without accents, so the
        index's title_norm column holds every candidate; a name whose accentless words change when written
        out (``written``) is left to the name table."""
        typed, folded = name_keys(name)
        if not folded or normalize(typed) != folded:
            return None
        with self.connect() as connection:
            rows = connection.execute(
                'SELECT a.article_id,p.title,p.body FROM articles a JOIN passages p '
                'ON p.rowid=a.first_passage WHERE a.title_norm=?',
                (folded,),
            ).fetchall()
        found = [
            article_id
            for article_id, title, body in rows
            if written(title) == typed
            and not title.endswith(DISAMBIGUATION)
            and (name.isupper() or typed not in article_names(title, body)[1])
        ]
        return found[0] if len(found) == 1 else None

    def mentions(self, article_id):
        """Passages of the index (at most MENTION_LIMIT looked at) containing the article's whole title as
        written, accents included ("Đà Nẵng" and "Dã Năng" count apart): how well known the article is. A title
        with a parenthesis ("Messi (phim 2014)") must occur in full, so it rarely does."""
        if article_id not in self._mentions:
            title = self.names().titles[article_id]
            phrase = normalize(title)
            target = re.compile(r"(?<!\w)" + re.escape(written(title)) + r"(?!\w)")
            count = 0
            if phrase:
                with self.connect() as connection:
                    rows = connection.execute(
                        "SELECT body FROM passages WHERE passages MATCH ? LIMIT ?",
                        ('body_terms : "' + phrase + '"', self.MENTION_LIMIT),
                    )
                    count = sum(1 for (body,) in rows if target.search(written(body)))
            self._mentions[article_id] = count
        return self._mentions[article_id]

    def best_known(self, ids):
        """The article of ``ids`` mentioned at least RATIO times as often as any other and LEAST times, or None."""
        counts = sorted(((self.mentions(i), i) for i in ids), reverse=True)
        if not counts or counts[0][0] < self.LEAST or (len(counts) > 1 and counts[0][0] < self.RATIO * counts[1][0]):
            return None
        return counts[0][1]

    def held(self, article_id):
        """Whether the index holds the article and it is not a disambiguation page."""
        row = self.first_passage(article_id)
        return row is not None and not row[0].endswith(DISAMBIGUATION)

    def lookup(self, name, *, accented=None):
        """(article_id, how it was found) for ``name``, or (None, None): the names of the index's own articles
        (``indexed``), then, when the index has a name store (``NameStore``), Wikipedia's redirects and the
        short articles the index leaves out. ``accented`` as in ``indexed``.

        An article found by its exact title stays. Otherwise a redirect from ``name`` to an article of the
        index is the answer ("redirect"); a redirect to a section of an article or to a page the index does
        not hold decides nothing. A name still without an article is asked of the short articles ("short
        article", "redirect to a short article"), then, unless the text is typed without accents, read as a
        name after a word for its kind (``kinded``, "kind before the name") and, with SHARED_NAMES, as a name
        several pages share (``meaning``, "best-known meaning")."""
        found, how = self.indexed(name, accented=accented)
        if how == "title":
            return found, how
        if self.store is not None:
            target = self.store.redirect(name, accented=has_accents(name) if accented is None else accented)
            if target is not None and not target[1] and self.held(target[0]):
                return target[0], "redirect"
            if found is None:
                found, how = self.store.short(name)
        if found is None and accented is not False:
            readers = [(self.kinded, "kind before the name")]
            if self.SHARED_NAMES:
                readers.append((self.meaning, "best-known meaning"))
            for reader, label in readers:
                found = reader(name)
                if found is not None:
                    return found, label
            return None, None
        return found, how

    def indexed(self, name, *, accented=None):
        """(article_id, how it was found) for ``name`` among the index's own articles, or (None, None).
        ``accented``: whether the text the name comes from is typed with accents (default: whether ``name``
        has any); only text typed without them is matched with names without accents."""
        typed, folded = name_keys(name)
        if not folded:
            return None, None
        found = self.exact_title(name)
        if found is not None:
            return found, "title"
        index = self.names()
        accented = has_accents(name) if accented is None else accented
        capitals = name.isupper()
        matches = lambda table, key: [
            (i, kind) for i, kind in table.get(key, {}).items() if capitals or key not in index.acronyms.get(i, ())
        ]
        exact = [i for i, kind in matches(index.written, typed) if kind == "title"]
        if len(exact) == 1:
            return exact[0], "title"
        pool = dict(matches(index.written, typed))
        if not accented:
            for i, _ in matches(index.folded, folded):
                pool.setdefault(i, "without accents")
        words = name.split()
        crowded = False
        if len(words) <= 2 and all(word[:1].isupper() for word in words):
            short = index.last.get(typed, set()) if accented else index.last_folded.get(folded, set())
            crowded = len(short) > self.SHORT_CANDIDATES
            if not crowded:
                for i in short:
                    pool.setdefault(i, "short name")
        if len(pool) == 1 and not crowded and next(iter(pool.values())) != "short name":
            return next(iter(pool.items()))
        found = self.best_known(pool)
        return (found, pool[found]) if found else (None, None)

    def article(self, name, *, accented=None):
        """Opening passage of the article ``name`` refers to, or None.

        Case is ignored; accents count ("Ông Ba" does not find "Ông bà") unless ``name`` has none at all and
        ``accented`` is not True (a prompt typed with accents elsewhere: "Dung là" does not find "Dụng").
        - One article titled exactly ``name``: that article ("Curie" is the unit, not Marie Curie).
        - Otherwise every article that ``name`` could mean: a title without its parenthesis ("Messi" for
          "Messi (phim 2014)"), a name the opening sentence gives the subject ("Sài Gòn", "Mỹ"), a title or
          such name without accents when ``name`` is typed without them ("Ha Noi"), and, for one or two
          capitalized words, titles ending in ``name`` ("Messi" for "Lionel Messi") when at most
          SHORT_CANDIDATES do. A single candidate is taken, unless it is a short-name match or more than
          SHORT_CANDIDATES titles end in ``name``: then it must be well known. Among several, only the best
          known by a clear margin (``best_known``). A name written only in capitals ("ALI") matches only a name
          typed in capitals.
        - With a name store (``lookup``): the article a redirect from ``name`` leads to, and for a name still
          without an article the short article titled ``name`` or reached by a redirect from it; the passage
          is then that article's opening as the store holds it.
        ``match`` in the result says how the article was found.
        """
        found, match = self.lookup(name, accented=accented)
        if found is None:
            return None
        title, url, body = self.store.article(found) if match in SHORT_MATCHES else self.first_passage(found)
        return {"article_id": found, "title": title, "url": url, "excerpt": body, "match": match}

    def search(self, query, *, limit=3):
        if not isinstance(query, str) or not query.strip() or len(query) > 800:
            raise ValueError("Nhập câu hỏi từ 1 đến 800 ký tự.")
        if type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError("limit must be 1..5")
        base = {
            "mode": "quoted_reference_search",
            "query": query,
            "corpus_date": self.meta['corpus_date'],
            "sources": [],
            "model_generated": False,
            'index_sha256': self.meta['database_sha256'],
        }
        norm = normalize(query)
        if any(p in norm for p in CURRENT) or any(int(y) > 2023 for y in re.findall(r"\b20\d{2}\b", norm)):
            return {
                **base,
                "status": "needs_current_source",
                "text": "Kho tài liệu này chốt năm 2023, không đủ để xác nhận thông tin hiện tại. Hãy tra nguồn cập nhật cho câu hỏi này.",
            }
        words = terms(query)
        if not words:
            return {**base, "status": "not_found", "text": "Hãy nhập tên hoặc chủ đề cụ thể cần tra cứu."}
        expression = " OR ".join('"' + word + '"' for word in words)
        uri = "file:" + quote(self.database.as_posix(), safe="/:") + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            topic = re.sub(r'^(?:cho biet|tim hieu ve|gioi thieu ve|thong tin ve) ', '', norm)
            topic = re.sub(r' (?:la gi|la ai)$', '', topic)
            exact = connection.execute(
                'SELECT p.article_id,p.title,p.url,p.body,0 FROM articles a JOIN passages p ON p.rowid=a.first_passage WHERE a.title_norm IN (?,?)',
                (topic, norm),
            ).fetchall()
            accented_topic = re.sub(r'\s+(?:là gì|là ai|la gi|la ai)[\s?!.]*$', '', query.casefold()).strip(' ?!.,')
            accented = [row for row in exact if row[1].casefold() == accented_topic]
            if accented:
                exact = accented
            if not exact:
                exact = connection.execute(
                    'SELECT p.article_id,p.title,p.url,p.body,0 FROM aliases x JOIN articles a ON a.article_id=x.article_id JOIN passages p ON p.rowid=a.first_passage WHERE x.alias_norm=?',
                    (topic,),
                ).fetchall()
            candidates = (
                exact
                or connection.execute(
                    "SELECT article_id,title,url,body,bm25(passages,0,0,0,0,2,1) FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,0,0,0,2,1) LIMIT 160",
                    (expression,),
                ).fetchall()
            )
        accepted = []
        for article_id, title, url, body, rank in candidates:
            body_words = set(normalize(title + " " + body).split())
            matched = [w for w in words if w in body_words]
            coverage = len(matched) / len(words)
            exact_title = normalize(title) in (norm, topic)
            normalized_body = normalize(body)
            aliases = introduction_aliases(body)
            explicit_alias = ' '.join(words) in aliases and len(aliases) > 1
            adjacent = sum(
                ' '.join(words[i : i + 2]) in normalize(title) + ' ' + normalized_body for i in range(len(words) - 1)
            )
            if not (exact_title or explicit_alias) and (
                coverage < (1.0 if len(words) <= 4 else 0.8) or len(words) == 1 or adjacent == 0
            ):
                continue
            # Short topic queries must occur as a phrase, not unrelated homophones.
            if not exact_title and len(words) <= 3 and ' '.join(words) not in normalize(title) + ' ' + normalized_body:
                continue
            score = -rank * (0.5 + coverage) + (20 if exact_title else 10 if explicit_alias else 0) + adjacent
            accepted.append(
                (
                    score,
                    {
                        "article_id": article_id,
                        "title": title,
                        "url": url,
                        "excerpt": body,
                        "matched_terms": matched,
                        "coverage": coverage,
                    },
                )
            )
        selected = []
        seen = set()
        for _, result in sorted(accepted, key=lambda x: -x[0]):
            if result['article_id'] in seen:
                continue
            seen.add(result['article_id'])
            selected.append(result)
            if len(selected) == limit:
                break
        if not selected:
            return {
                **base,
                "status": "not_found",
                "text": "Chưa tìm thấy đoạn tài liệu đủ phù hợp trong kho cục bộ. Tôi không có căn cứ để tự tạo câu trả lời; hãy thử tên chủ đề cụ thể hơn.",
            }
        text = ["Các đoạn trích từ tài liệu đã lưu (Wikipedia 2023):"]
        for i, r in enumerate(selected, 1):
            text += [f"\n[{i}] {r['title']}", r['excerpt'], r['url']]
        return {**base, "status": "found", "sources": selected, "text": "\n".join(text)}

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

STOP = set("la gi cua co va cac mot nhung cho o duoc nay do hay nhu ve voi thi ai bao nhieu the nao tai sao toi ban hay cho biet xin hoi".split())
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
    return list(dict.fromkeys(t for t in normalize(text).split() if t not in STOP and len(t)>1))[:24]


def introduction_aliases(text):
    prefix=re.split(r'\(|,| là ',text.casefold(),maxsplit=1)[0]
    parts=re.split(r'\s+(?:hay|hoặc|còn gọi là)\s+',prefix)
    return {normalize(part.strip()) for part in parts if 1<len(part.strip())<=100} if len(parts)>1 else set()


def written(text):
    """``text`` as typed, for comparison: NFC, single spaces, case ignored, accents kept."""
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def has_accents(text):
    return "đ" in text.casefold() or any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", text))


_NAME_MARKERS = re.compile(
    r"(?<!\w)(?:hay còn được gọi là|hay còn gọi là|còn được gọi là|còn gọi là|thường được gọi là|thường gọi là|"
    r"được gọi là|gọi tắt là|ngắn gọn là|tên gọi khác là|tên khác là|tên đầy đủ là|tên chính thức là|"
    r"viết tắt là|tức là|hay|hoặc)(?!\w)")
_INNER_NAMES = re.compile(r"(tiếng [^:;()]{1,25}?:|viết tắt:?|tên khác:?)\s*([^:;]+)")
_PART_EDGE = " \t,;:.-–—\"'“”‘’«»"


def _name(part, *, capital_first):
    part = part.strip(_PART_EDGE)
    words = part.split()
    if not (1 < len(part) <= 60 and 0 < len(words) <= 6):
        return None
    return part if (part[:1].isupper() or part[:1].isdigit() if capital_first
                    else any(word[:1].isupper() for word in words)) else None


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
            if inner[found.end():found.end() + 1] == ":":
                parts = parts[:-1]
            for part in parts:
                if (name := _name(part, capital_first=True)):
                    names.append(name)
    previous = None
    while previous != sentence:
        previous, sentence = sentence, re.sub(r"\([^()]*\)", " ", sentence)
    copula = re.search(r"(?<!\w)là(?!\w)", _NAME_MARKERS.sub(lambda m: "|" * len(m.group()), sentence))
    if title is not None and normalize(title):
        lead = re.split(r"[,;]", _NAME_MARKERS.split(sentence[:copula.start()] if copula else sentence,
                                                     maxsplit=1)[0])[0].strip()
        if _sentence_word(lead) and not set(normalize(lead).split()) & set(normalize(title).split()):
            return []
    if copula:
        head = sentence[:copula.start()]
        if (name := _name(re.split(r"[,;]", _NAME_MARKERS.split(head, maxsplit=1)[0])[0], capital_first=False)):
            names.append(name)
        for marker in _NAME_MARKERS.finditer(head):
            following = _NAME_MARKERS.split(head[marker.end():], maxsplit=1)[0]
            if (name := _name(re.split(r"[,;]", following)[0], capital_first=False)):
                names.append(name)
    return list(dict.fromkeys(names))


PARTICLES = {"van", "von", "de", "da", "di", "du", "del", "della", "der", "den", "la", "le", "bin", "ibn", "al",
             "y", "e", "dos", "das", "do"}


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
    aliases = [name for name in head_names(body, translations=proper_name(base), title=base)
               if not typed_title.startswith(keys(name)[0] + ",")]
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
                'SELECT a.article_id,p.title,p.body FROM articles a JOIN passages p ON p.rowid=a.first_passage'):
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


class ReferenceSearch:
    # Several articles for one name: the best known wins when it is mentioned at least RATIO times as often as
    # the next and at least LEAST times. A short name ("Messi") is tried only when at most SHORT_CANDIDATES
    # titles end in it. A lone candidate must also be mentioned LEAST times when it is a short-name match or
    # when more than SHORT_CANDIDATES titles end in the name ("Huy", "King": many people share it).
    RATIO = 3
    LEAST = 10
    SHORT_CANDIDATES = 30
    MENTION_LIMIT = 50000

    def __init__(self, folder):
        self.folder=Path(folder).resolve()
        self.meta=json.loads((self.folder/"index.json").read_text(encoding="utf-8"))
        if self.meta.get("format")!="mini-gpt-reference-v3":raise ValueError("Unsupported reference index")
        self.database=self.folder/"knowledge.sqlite"
        with self.database.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=self.meta["database_sha256"]:raise ValueError("Reference index checksum mismatch")
        self._names = None
        self._names_lock = threading.Lock()
        self._mentions = {}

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
            return connection.execute('SELECT p.title,p.url,p.body FROM articles a JOIN passages p '
                                      'ON p.rowid=a.first_passage WHERE a.article_id=?', (article_id,)).fetchone()

    def exact_title(self, name):
        """The one article titled exactly ``name``, as ``lookup`` finds it, without building the name table; None
        if there is not exactly one. Titles written like ``name`` have its words without accents, so the
        index's title_norm column holds every candidate; a name whose accentless words change when written
        out (``written``) is left to the name table."""
        typed, folded = name_keys(name)
        if not folded or normalize(typed) != folded:
            return None
        with self.connect() as connection:
            rows = connection.execute('SELECT a.article_id,p.title,p.body FROM articles a JOIN passages p '
                                      'ON p.rowid=a.first_passage WHERE a.title_norm=?', (folded,)).fetchall()
        found = [article_id for article_id, title, body in rows
                 if written(title) == typed and not title.endswith(DISAMBIGUATION)
                 and (name.isupper() or typed not in article_names(title, body)[1])]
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
                    rows = connection.execute("SELECT body FROM passages WHERE passages MATCH ? LIMIT ?",
                                              ('body_terms : "' + phrase + '"', self.MENTION_LIMIT))
                    count = sum(1 for (body,) in rows if target.search(written(body)))
            self._mentions[article_id] = count
        return self._mentions[article_id]

    def best_known(self, ids):
        """The article of ``ids`` mentioned at least RATIO times as often as any other and LEAST times, or None."""
        counts = sorted(((self.mentions(i), i) for i in ids), reverse=True)
        if not counts or counts[0][0] < self.LEAST or (len(counts) > 1 and counts[0][0] < self.RATIO * counts[1][0]):
            return None
        return counts[0][1]

    def lookup(self, name, *, accented=None):
        """(article_id, how it was found) for ``name``, or (None, None). ``accented``: whether the text the name
        comes from is typed with accents (default: whether ``name`` has any); only text typed without them
        is matched with names without accents."""
        typed, folded = name_keys(name)
        if not folded:
            return None, None
        found = self.exact_title(name)
        if found is not None:
            return found, "title"
        index = self.names()
        accented = has_accents(name) if accented is None else accented
        capitals = name.isupper()
        matches = lambda table, key: [(i, kind) for i, kind in table.get(key, {}).items()
                                      if capitals or key not in index.acronyms.get(i, ())]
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
        ``match`` in the result says how the article was found.
        """
        found, match = self.lookup(name, accented=accented)
        if found is None:
            return None
        title, url, body = self.first_passage(found)
        return {"article_id": found, "title": title, "url": url, "excerpt": body, "match": match}

    def search(self, query, *, limit=3):
        if not isinstance(query,str) or not query.strip() or len(query)>800:
            raise ValueError("Nhập câu hỏi từ 1 đến 800 ký tự.")
        if type(limit) is not int or not 1<=limit<=5:raise ValueError("limit must be 1..5")
        base={"mode":"quoted_reference_search","query":query,"corpus_date":self.meta['corpus_date'],
              "sources":[],"model_generated":False,'index_sha256':self.meta['database_sha256']}
        norm=normalize(query)
        if any(p in norm for p in CURRENT) or any(int(y)>2023 for y in re.findall(r"\b20\d{2}\b",norm)):
            return {**base,"status":"needs_current_source","text":"Kho tài liệu này chốt năm 2023, không đủ để xác nhận thông tin hiện tại. Hãy tra nguồn cập nhật cho câu hỏi này."}
        words=terms(query)
        if not words:return {**base,"status":"not_found","text":"Hãy nhập tên hoặc chủ đề cụ thể cần tra cứu."}
        expression=" OR ".join('"'+word+'"' for word in words)
        uri="file:"+quote(self.database.as_posix(),safe="/:")+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as connection:
            topic=re.sub(r'^(?:cho biet|tim hieu ve|gioi thieu ve|thong tin ve) ','',norm)
            topic=re.sub(r' (?:la gi|la ai)$','',topic)
            exact=connection.execute('SELECT p.article_id,p.title,p.url,p.body,0 FROM articles a JOIN passages p ON p.rowid=a.first_passage WHERE a.title_norm IN (?,?)',(topic,norm)).fetchall()
            accented_topic=re.sub(r'\s+(?:là gì|là ai|la gi|la ai)[\s?!.]*$','',query.casefold()).strip(' ?!.,')
            accented=[row for row in exact if row[1].casefold()==accented_topic]
            if accented:exact=accented
            if not exact:
                exact=connection.execute('SELECT p.article_id,p.title,p.url,p.body,0 FROM aliases x JOIN articles a ON a.article_id=x.article_id JOIN passages p ON p.rowid=a.first_passage WHERE x.alias_norm=?',(topic,)).fetchall()
            candidates=exact or connection.execute("SELECT article_id,title,url,body,bm25(passages,0,0,0,0,2,1) FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,0,0,0,2,1) LIMIT 160",(expression,)).fetchall()
        accepted=[]
        for article_id,title,url,body,rank in candidates:
            body_words=set(normalize(title+" "+body).split())
            matched=[w for w in words if w in body_words]
            coverage=len(matched)/len(words)
            title_words=set(normalize(title).split())
            exact_title=normalize(title) in (norm,topic)
            normalized_body=normalize(body)
            aliases=introduction_aliases(body)
            explicit_alias=' '.join(words) in aliases and len(aliases)>1
            adjacent=sum(' '.join(words[i:i+2]) in normalize(title)+' '+normalized_body for i in range(len(words)-1))
            if not (exact_title or explicit_alias) and (coverage<(1.0 if len(words)<=4 else 0.8) or len(words)==1 or adjacent==0):continue
            # Short topic queries must occur as a phrase, not unrelated homophones.
            if not exact_title and len(words)<=3 and ' '.join(words) not in normalize(title)+' '+normalized_body:continue
            score=-rank*(0.5+coverage)+(20 if exact_title else 10 if explicit_alias else 0)+adjacent
            accepted.append((score,{"article_id":article_id,"title":title,"url":url,
                         "excerpt":body,"matched_terms":matched,"coverage":coverage}))
        selected=[];seen=set()
        for _,result in sorted(accepted,key=lambda x:-x[0]):
            if result['article_id'] in seen:continue
            seen.add(result['article_id']);selected.append(result)
            if len(selected)==limit:break
        if not selected:
            return {**base,"status":"not_found","text":"Chưa tìm thấy đoạn tài liệu đủ phù hợp trong kho cục bộ. Tôi không có căn cứ để tự tạo câu trả lời; hãy thử tên chủ đề cụ thể hơn."}
        text=["Các đoạn trích từ tài liệu đã lưu (Wikipedia 2023):"]
        for i,r in enumerate(selected,1):text += [f"\n[{i}] {r['title']}",r['excerpt'],r['url']]
        return {**base,"status":"found","sources":selected,"text":"\n".join(text)}

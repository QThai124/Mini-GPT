"""One sentence of the reference index as the passage, when it opens with the prompt's own words.

``inference.grounding`` puts the opening of the subject's article before the prompt. In two cases one sentence
goes there instead, alone, and the decoding holds the copy to it (``inference.defaults.sentence_settings``).

Article sentence (``article_sentence``). The prompt goes on after its subject with more than the bare copula
("Hà Nội có", not "Hà Nội là"), no sentence of the opening shown goes on with those words, and a sentence of the
article's stored paragraphs has the subject in subject place followed by exactly those words. Subject place: the
subject's name, as the prompt writes it or as the article's title does, at the start of the sentence or right
after a comma, semicolon or colon; or a pronoun or the head noun of the article's definition opening the
sentence ("Ông sinh …", "Thành phố có …"), which counts only in the first sentence of a paragraph or after a
sentence that itself opens with the subject ("Cha của X là Y. Ông sinh năm …" is not read as X). The pronoun or
noun is replaced by the subject as the prompt writes it, so the passage starts with the prompt's own words.

Stored sentence (``stored_sentence``). The lookup finds no article, the prompt has at least MIN_WORDS words (or
two words closed by a comma: "Năm 1945,") and
names no subject the index knows (a name several articles share was declined on purpose), and a stored sentence
of any article opens with exactly the prompt's words, upper and lower case alike, with the prompt's commas,
semicolons and colons at the same places, and goes on for at least MIN_REST words. Among several: the opening
sentence of an article, then the first sentence of a later paragraph, then any other; inside a class a sentence
whose next two words are no pronoun or demonstrative comes first, then the lower row of the index.

An article sentence may also come from the opening shown, when the prompt goes on with words other than "là"
(the decoding then holds the copy to that one sentence), from the body of the article (``deep_sentences`` of the
index: a sentence that opens with the article's name and holds nothing that leans on the sentence before it),
or, when the article itself has none, from an article whose title holds the subject's name ("Hiện tượng tự quay
của Trái Đất" for "Trái Đất"): its opening sentence or the first sentence of one of its paragraphs, when it
opens with the whole prompt. A subject of one capitalized word without "là" ("Paris có") is taken only when its
article gives such a sentence (``lone_sentence``).

Left out in both cases: a sentence that stops at an initial, a dotted acronym or a title ("… bởi Joseph A.",
"… cùng với Nkana F.C.", "… do GS."): the splitter cut it in two. For a stored sentence also one that is not closed, keeps a bracket once parentheses are dropped, has more than
MAX_SENTENCE_WORDS words, was left half in English, or belongs to an article whose title begins with the
prompt's words and goes on (the prompt stops inside that title).
"""

import re

from inference.grounding import strip_parentheses
from inference.retrieval import normalize, written

MIN_WORDS = 3
MIN_REST = 3
MAX_SENTENCE_WORDS = 45
HITS = 3000  # stored paragraphs read for one prompt
LATER_PASSAGES = 8  # stored paragraphs of the article read after its first
_WORD = re.compile(r"\w+")
_PART = re.compile(r"\w+|[,;:]")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_COPULA = re.compile(r" là(?!\w)")
_PARENTHESIS_END = re.compile(r"\s*\([^()]*\)$")
_BRACKET = re.compile(r"[()\[\]{}]")  # left by nested or unbalanced parentheses
_CUT = re.compile(r"(?:[A-ZĐ]\.)+|(?:Jr|Sr|St|Dr|Mr|Mrs|Ms|TP|Tp|TS|ThS|GS|PGS)\.")
_FOREIGN = re.compile(
    r"(?<!\w)(?:the|of|and|is|are|was|were|which|with|from|having|been|through|most|their|this|"
    r"that|for|its|has|have)(?!\w)"
)
BEFORE_SUBJECT = (",", ";", ":")
# "Họ" is left out: it stands for several people ("Họ gặp nhau năm 1892" is not about the one subject).
PRONOUNS = ("Ông", "Bà", "Cô", "Anh", "Nó", "Chúng")
# Words after the prompt that point back to something said before ("Ông là cha …" after "Năm 1802,").
REFERRING = {"ông", "bà", "cô", "anh", "nó", "chúng", "họ", "này", "đó", "đây", "ấy", "kia", "y", "hắn", "gã"}
# Words by which a sentence from the body of an article leans on the sentence before it ("… của sự xâm chiếm
# này", "… vì thế không phải là …"); such a sentence is not taken out of its place.
LEANING = {"này", "đó", "đây", "ấy", "kia", "nó"}
LEANING_PHRASES = ("vì thế", "vì vậy", "do vậy", "như vậy", "như thế")
# Phrases of time with one of those words that point to nothing said before.
NOT_LEANING = ("gần đây", "trước đây", "sau này", "trước kia", "xưa kia")
# The word before "là" in naming phrases ("còn được gọi là", "chính thức là", "tức là", "gọi tắt là").
NAMING_WORDS = {
    "gọi",
    "thức",
    "tức",
    "tắt",
    "gọn",
    "khác",
    "đủ",
    "nghĩa",
    "danh",
    "đọc",
    "âm",
    "hiệu",
    "biến",
    "tên",
    "anh",
    "việt",
    "pháp",
    "latinh",
    "hán",
    "sinh",
}
# Words before "là" that qualify it: "từng là", "vốn là", "được coi là", "có thể là", "không phải là".
QUALIFIERS = {
    "từng",
    "vốn",
    "nguyên",
    "hiện",
    "sẽ",
    "không",
    "chưa",
    "đã",
    "cũng",
    "vẫn",
    "còn",
    "coi",
    "xem",
    "cho",
    "thể",
    "phải",
    "đều",
    "chỉ",
    "như",
    "vừa",
    "sắp",
    "đang",
    "mới",
}
# How a clause that states something about the sentence's subject may begin.
CLAUSE_VERBS = {
    "là",
    "được",
    "có",
    "thuộc",
    "nằm",
    "từng",
    "đã",
    "cách",
    "do",
    "gồm",
    "thường",
    "hiện",
    "giáp",
    "chuyên",
    "giữ",
    "đạt",
    "giành",
    "đoạt",
    "chảy",
    "chiếm",
}
CLAUSE_PHRASES = {
    "bao gồm",
    "tọa lạc",
    "toạ lạc",
    "nổi tiếng",
    "trực thuộc",
    "hoạt động",
    "ra mắt",
    "ra đời",
    "trở thành",
    "sử dụng",
    "phát hành",
    "diễn ra",
    "bắt đầu",
    "bắt nguồn",
    "kết thúc",
    "phân bố",
    "kéo dài",
    "xảy ra",
    "tồn tại",
    "phục vụ",
    "thành lập",
    "dẫn đến",
    "tham gia",
    "giành được",
    "đạt được",
    "thi đấu",
    "làm việc",
    "sinh sống",
    "mang tên",
    "lấy tên",
    "đóng vai",
}
CLAUSE_LINKS = ("và ", "đồng thời ", "cũng ")
# Words after "Ông", "Cô", "Anh", "Họ" … that continue a noun phrase instead of opening a predicate
# ("Anh giáo", "Cô gái", "Ông nội", "Họ này", "Chúng tôi").
PRONOUN_STOP = {
    "giáo",
    "em",
    "hùng",
    "gái",
    "bé",
    "con",
    "chủ",
    "nội",
    "ngoại",
    "hàng",
    "này",
    "đó",
    "kia",
    "ta",
    "tôi",
    "quốc",
    "ngữ",
    "văn",
    "lão",
    "cụ",
    "trai",
    "chị",
    "ấy",
    "mình",
    "nó",
    "và",
    "hay",
    "hoặc",
}
# Head nouns of a definition that a later sentence may use as its subject ("Thành phố có …", "Loài này …").
HEAD_NOUNS = (
    "thành phố",
    "thị trấn",
    "thị xã",
    "tỉnh",
    "huyện",
    "quận",
    "xã",
    "làng",
    "bang",
    "vùng",
    "quốc gia",
    "hòn đảo",
    "đảo",
    "con sông",
    "sông",
    "dãy núi",
    "núi",
    "hồ",
    "bộ phim",
    "phim",
    "album",
    "bài hát",
    "ca khúc",
    "cuốn sách",
    "tiểu thuyết",
    "tác phẩm",
    "trò chơi",
    "công ty",
    "tập đoàn",
    "trường",
    "đội",
    "câu lạc bộ",
    "loài",
    "chi",
    "giải đấu",
    "trận đánh",
    "chiến dịch",
    "tổ chức",
    "sân bay",
    "nhà ga",
    "con tàu",
    "ngôi chùa",
    "chùa",
    "đền",
    "nhà thờ",
    "cây cầu",
    "khu bảo tồn",
    "vườn quốc gia",
)


def sentences(text):
    return [sentence for sentence in _SENTENCE_END.split(text.strip()) if sentence]


def base_name(title):
    """The title without a trailing parenthesis: "Messi" for "Messi (phim 2014)"."""
    return _PARENTHESIS_END.sub("", title).strip()


def is_closed(text):
    """Whether ``text`` ends at a sentence end (a stop inside a closing quotation mark counts)."""
    return text.rstrip().rstrip("\"'”’»").endswith((".", "!", "?", "…"))


def cut_short(sentence):
    """Whether ``sentence`` stops at an initial, a dotted acronym or a title, where the sentence splitter may
    have cut a sentence in two."""
    words = sentence.split()
    return bool(words) and _CUT.fullmatch(words[-1]) is not None


def _squeeze(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _spans(text):
    return [(match.group().lower(), match.start(), match.end()) for match in _WORD.finditer(text)]


def lowered(text):
    """The words of ``text`` in lower case."""
    return [match.group().lower() for match in _WORD.finditer(text)]


def _parts(text):
    """Words in lower case and the marks , ; : between them, in order."""
    return [part.lower() for part in _PART.findall(text)]


def clause_start(text):
    """``text`` without a leading link word if it begins like a clause about the subject, else None."""
    for link in CLAUSE_LINKS:
        if text.startswith(link):
            text = text[len(link) :]
            break
    words = text.split()
    if not words:
        return None
    if words[0] in CLAUSE_VERBS or " ".join(words[:2]) in CLAUSE_PHRASES:
        return text
    return None


def definition_rest(name, first):
    """(the first sentence without parentheses, its text after the defining "là"). The first is None if the
    sentence does not start with the name; the second is None without a usable "là". After "<name>, …" the
    defining "là" is the first one that follows a comma ("<name>, tên tiếng Anh là Y, là Z"); otherwise it is
    the first one not ending a naming phrase. A "là" qualified by the word before it ("từng là", "được coi
    là") gives no definition, since "<name> là …" would say something else."""
    if not written(first).startswith(written(name)):
        return None, None
    clean = strip_parentheses(first)
    if not written(clean).startswith(written(name)):
        return None, None
    apposition = clean[len(name) :].lstrip().startswith(",")
    for match in _COPULA.finditer(clean, len(name)):
        before = clean[: match.start()]
        words = before.split()
        last = written(words[-1].strip(",;:")) if words else ""
        if apposition:
            if not before.rstrip().endswith(","):
                continue
        elif last in NAMING_WORDS:
            continue
        elif last in QUALIFIERS:
            return clean, None
        return clean, clean[match.end() :]
    return clean, None


def head_noun(rest):
    """The head noun of a definition ("thành phố" in " một thành phố ở …"), if it is a known one."""
    text = " ".join(written(rest).split()[:6])
    for noun in HEAD_NOUNS:
        if re.search(rf"(?<!\w){re.escape(noun)}(?!\w)", text):
            return noun
    return None


def _predicate(rest):
    """Whether ``rest`` starts with a lowercase word that can open a predicate after a pronoun."""
    words = rest.split()
    return bool(words) and words[0][0].isalpha() and words[0][0].islower() and words[0] not in PRONOUN_STOP


def referring_subject(sentence, noun):
    """The sentence's text after its subject when it opens with a pronoun followed by a predicate ("Ông sinh
    …", not "Ông nội …") or with the definition's head noun followed by "này"/"đó" or by a clause verb ("Thành
    phố có …", not "Thành phố lớn nhất …"); else None."""
    for pronoun in PRONOUNS:
        if sentence.startswith(pronoun + " "):
            rest = sentence[len(pronoun) + 1 :]
            for extra in ("ấy ", "ta "):
                if rest.startswith(extra):
                    rest = rest[len(extra) :]
            return rest if _predicate(rest) else None
    if noun is not None:
        head = noun[0].upper() + noun[1:]
        if sentence.startswith(head + " "):
            rest = sentence[len(head) + 1 :]
            for extra in ("này ", "đó "):
                if rest.startswith(extra):
                    rest = rest[len(extra) :]
                    return rest if _predicate(rest) else None
            return clause_start(rest)
    return None


def tail_of(prompt, subject):
    """The prompt's words after the subject, lower case; None when the prompt does not start with the subject."""
    words, name = lowered(prompt), lowered(subject)
    if not name or words[: len(name)] != name:
        return None
    return words[len(name) :]


def subject_places(sentence, names, noun):
    """[(index of the first word after the subject, characters to replace or None, kind)] for every place where
    ``sentence`` has the subject in subject place; kind is "start", "inner" (after a comma) or "pronoun"."""
    tokens = _spans(sentence)
    words = [token[0] for token in tokens]
    found = []
    for name in names:
        size = len(name)
        for at in range(len(words) - size + 1):
            if words[at : at + size] != name:
                continue
            before = sentence[: tokens[at][1]].rstrip()
            if not before:
                found.append((at + size, None, "start"))
            elif before.endswith(BEFORE_SUBJECT):
                found.append((at + size, None, "inner"))
    rest = referring_subject(sentence, noun)
    if rest is not None and sentence.endswith(rest):
        cut = len(sentence) - len(rest)
        index = next((i for i, token in enumerate(tokens) if token[1] >= cut), len(tokens))
        found.append((index, cut, "pronoun"))
    return found


def read(parts, names, noun):
    """[(index, sentence without parentheses, places that count)] for the sentences of one paragraph. A pronoun
    or head noun counts in the first sentence and after a sentence that opens with the subject."""
    rows, about = [], True
    for index, raw in enumerate(parts):
        sentence = strip_parentheses(raw)
        places = subject_places(sentence, names, noun)
        valid = [place for place in places if place[2] != "pronoun" or about]
        rows.append((index, sentence, valid))
        about = any(place[2] in ("start", "pronoun") for place in valid)
    return rows


def continuation(sentence, places, tail):
    """(characters to replace or None,) for the first place followed by ``tail`` and at least one more word."""
    words = lowered(sentence)
    for index, cut, _ in places:
        if words[index : index + len(tail)] == tail and len(words) > index + len(tail):
            return (cut,)
    return None


def stands_alone(sentence, start):
    """Whether the words of ``sentence`` from the word at ``start`` on hold nothing that leans on an earlier
    sentence (LEANING, LEANING_PHRASES; "gần đây", "trước đây" and the like do not)."""
    text = " " + " ".join(lowered(sentence)[start:]) + " "
    for phrase in NOT_LEANING:
        text = text.replace(" " + phrase + " ", " , ")
    return not any(word in LEANING for word in text.split()) and not any(phrase in text for phrase in LEANING_PHRASES)


def _defined(first, name, tail):
    """Whether the opening's defining sentence continues a tail that starts with the copula."""
    _, rest = definition_rest(name, first)
    return rest is not None and lowered(rest)[: len(tail) - 1] == tail[1:]


def article_sentence(search, source, prompt, opening, tokenizer, room, *, beyond=True):
    """(sentence, note) when a sentence of the subject's article goes on with the prompt's words and the opening
    shown does not; else None. ``source`` is the article ``Grounding.source`` found, ``opening`` the passage the
    app would show, ``room`` the tokens a passage may take. With ``beyond`` the body of the article and the
    articles whose titles hold the subject's name are read after the stored paragraphs."""
    subject = source["subject"]
    tail = tail_of(prompt, subject)
    if not tail or tail == ["là"]:
        return None
    title = base_name(source["title"])
    names = [lowered(subject)]
    if lowered(title) not in names:
        names.append(lowered(title))
    whole = sentences(source["excerpt"])
    rest = definition_rest(title, whole[0])[1] if whole else None
    noun = head_noun(rest) if rest else None
    shown = sentences(opening)
    fits = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids) <= room
    if tail[0] == "là":
        # The opening shown, or its defining sentence, goes on with the prompt's words: it stays as it is.
        if any(continuation(sentence, places, tail) for _, sentence, places in read(shown, names, noun)) or (
            whole and (_defined(whole[0], title, tail) or _defined(whole[0], subject, tail))
        ):
            return None
    else:
        # A sentence of the opening shown goes on with the prompt's words: that sentence alone, so that the
        # copy is held to it to its end.
        for index, sentence, places in read(shown, names, noun):
            match = continuation(sentence, places, tail)
            if match is None:
                continue
            added = sentence if match[0] is None else f"{subject} {sentence[match[0]:]}"
            if cut_short(sentence) or not fits(added):
                return None
            return added, {"paragraph": 0, "sentence": index, "rewritten": match[0] is not None, "shown": True}
    held = {_squeeze(strip_parentheses(part)) for part in shown}
    bodies = [source["excerpt"], *search.later_passages(source["article_id"], LATER_PASSAGES)]
    for paragraph, body in enumerate(bodies):
        for index, sentence, places in read(sentences(body), names, noun):
            if paragraph == 0 and _squeeze(sentence) in held:
                continue
            match = continuation(sentence, places, tail)
            if match is None or cut_short(sentence):
                continue
            cut = match[0]
            added = sentence if cut is None else f"{subject} {sentence[cut:]}"
            if not fits(added):
                continue
            return added, {"paragraph": paragraph, "sentence": index, "rewritten": cut is not None}
    if not beyond:
        return None
    return body_sentence(search, source, subject, title, names, tail, fits) or related_sentence(
        search, source, prompt, subject, tail, fits
    )


def body_sentence(search, source, subject, title, names, tail, fits):
    """(sentence, note) for the first sentence from the body of the article (``deep_sentences``) that opens
    with the subject, goes on with ``tail`` and stands alone; else None. A sentence that opens with another
    name of the article than the prompt's, or with the last word of a proper name ("Einstein sinh ra …" for
    "Albert Einstein sinh"), is rewritten to open with the subject as the prompt writes it."""
    rows = getattr(search, "deep_sentences", lambda article_id: [])(source["article_id"])
    last = lowered(title)[-1:]
    for place, (kind, sentence) in enumerate(rows):
        spans = _spans(sentence)
        words = [span[0] for span in spans]
        for name in ([*names, last] if kind == "short" and last not in names else names):
            size = len(name)
            if (
                not size
                or words[:size] != name
                or words[size : size + len(tail)] != tail
                or len(words) <= size + len(tail)
            ):
                continue
            if not stands_alone(sentence, size + len(tail)):
                break
            added = sentence if name == names[0] else subject + sentence[spans[size - 1][2] :]
            if fits(added):
                return added, {"body": place, "rewritten": added != sentence}
            break
    return None


def related_sentence(search, source, prompt, subject, tail, fits):
    """(sentence, note) for a stored sentence that opens with the whole prompt in an article whose title holds
    the subject's name: the opening sentence of that article or the first sentence of one of its paragraphs,
    standing alone; else None. Only for a prompt that goes on with words other than "là". The note names the
    article in ``other``."""
    if tail[0] == "là":
        return None
    name, size = lowered(subject), len(lowered(prompt))
    for rank, _, article_id, title, url, index, sentence in stored_sentences(
        search, prompt, leave_out=source["article_id"]
    ):
        if rank[0] > 1:
            break
        words = lowered(base_name(title))
        if not any(words[at : at + len(name)] == name for at in range(len(words) - len(name) + 1)):
            continue
        if stands_alone(sentence, size) and fits(sentence):
            return sentence, {
                "other": {"article_id": article_id, "title": title, "url": url},
                "place": rank[0],
                "sentence": index,
            }
    return None


def lone_sentence(search, found, prompt, tokenizer, room):
    """(sentence, note) for a prompt that opens with one capitalized word and goes on with other words ("Paris
    có"), when ``found`` is the article of that word and the article gives a sentence with those words; else
    None. The opening is not shown for such a prompt: without a sentence the word is not read as a subject."""
    source = {**found, "subject": prompt.split()[0].strip(",;:")}
    tail = tail_of(prompt, source["subject"])
    if not tail or tail[0] == "là":
        return None
    return article_sentence(search, source, prompt, "", tokenizer, room)


def opening_answers(source, prompt, opening):
    """Whether a sentence of the opening shown has the subject in subject place followed by the prompt's own
    words after its subject: the first case in which ``article_sentence`` leaves the opening where it is."""
    subject = source["subject"]
    tail = tail_of(prompt, subject)
    if not tail:
        return False
    title = base_name(source["title"])
    names = [lowered(subject)]
    if lowered(title) not in names:
        names.append(lowered(title))
    whole = sentences(source["excerpt"])
    rest = definition_rest(title, whole[0])[1] if whole else None
    noun = head_noun(rest) if rest else None
    return any(continuation(sentence, places, tail) for _, sentence, places in read(sentences(opening), names, noun))


def declined(search, names, accented):
    """Whether one of the prompt's subjects (``inference.grounding.subject_candidates``) is a name the index
    knows although the lookup settled on no article for the prompt."""
    return any(search.known_name(name, accented=accented) for name in names)


def stored_sentences(search, prompt, *, leave_out=None):
    """[(rank, row, article_id, title, url, sentence index, sentence)] for the stored sentences that open with
    the prompt's words and marks, best first. ``leave_out``: an article whose sentences do not count."""
    words = lowered(prompt)
    asked = _parts(prompt)
    phrase = normalize(prompt)
    # Two words count when a comma closes them ("Năm 1945,"): an opening phrase that is whole.
    if (len(words) < MIN_WORDS and not (len(words) == 2 and asked[-1:] == [","])) or not phrase:
        return []
    found = []
    for row, article_id, title, url, body, first in search.passages_with(phrase, HITS):
        if article_id == leave_out:
            continue
        name = lowered(_PARENTHESIS_END.sub("", title))
        if len(name) > len(words) and name[: len(words)] == words:
            continue  # the prompt stops inside this article's title: the sentence is about a thing so named
        for index, raw in enumerate(sentences(body)):
            sentence = _opening_as(raw, words, asked)
            if sentence is None:
                continue
            got = lowered(sentence)
            place = 0 if index == 0 and row == first else 1 if index == 0 else 2
            refers = any(word in REFERRING for word in got[len(words) : len(words) + 2])
            found.append(((place, refers, row, index), row, article_id, title, url, index, sentence))
    return sorted(found)


def _opening_as(raw, words, asked):
    """The sentence ``raw`` without its parentheses when it opens with the words ``words`` and the marks of
    ``asked`` (``lowered`` and ``_parts`` of a prompt), goes on for MIN_REST words or more and can stand as a
    passage; else None."""
    sentence = strip_parentheses(raw)
    got = lowered(sentence)
    if got[: len(words)] != words or not len(words) + MIN_REST <= len(got) <= MAX_SENTENCE_WORDS:
        return None
    if _parts(sentence)[: len(asked)] != asked:
        return None
    if not is_closed(sentence) or _BRACKET.search(sentence) or cut_short(sentence):
        return None
    if len(_FOREIGN.findall(sentence)) >= 2:
        return None  # a sentence left half in English ("Con trưởng thành bay through hầu hết the summer …")
    return sentence


def own_sentence(search, source, prompt, tokenizer, room):
    """(sentence, note) for the first sentence of the article's stored paragraphs that opens with exactly the
    prompt's words, under the tests of ``stored_sentences``, and fits ``room`` tokens; else None. For a prompt
    whose subject is followed by words before "là" ("Thành Thử hiện là"): the article's own sentence with them."""
    words, asked = lowered(prompt), _parts(prompt)
    if len(words) < MIN_WORDS:
        return None
    bodies = [source["excerpt"], *search.later_passages(source["article_id"], LATER_PASSAGES)]
    for paragraph, body in enumerate(bodies):
        for index, raw in enumerate(sentences(body)):
            sentence = _opening_as(raw, words, asked)
            if sentence is not None and len(tokenizer.encode(sentence, add_special_tokens=False).ids) <= room:
                return sentence, {"paragraph": paragraph, "sentence": index, "rewritten": False}
    return None


def stored_sentence(search, prompt, tokenizer, room, *, leave_out=None):
    """(sentence, record of its article) for the best stored sentence that opens with the prompt's words and
    fits ``room`` tokens; else None. Not asked for a prompt whose subject the lookup found or declined."""
    rows = stored_sentences(search, prompt, leave_out=leave_out)
    size = len(lowered(prompt))
    length = getattr(search, "page_length", None)
    if size < MIN_WORDS and length is not None:
        # An opening phrase of two words ("Năm 1945,") opens hundreds of sentences: only the opening sentence of
        # an article or of a paragraph, written with a capital letter or a digit first (a paragraph that starts
        # small is a piece of something else), standing alone, and the one from the longest article first.
        rows = [
            row
            for row in rows
            if row[0][0] <= 1
            and not row[0][1]
            and stands_alone(row[6], size)
            and (row[6][:1].isupper() or row[6][:1].isdigit())
        ]
        rows.sort(key=lambda row: (-(length(row[2]) or 0), row[1], row[5]))
    for rank, _, article_id, title, url, index, sentence in rows:
        if len(tokenizer.encode(sentence, add_special_tokens=False).ids) <= room:
            return sentence, {
                "subject": None,
                "article_id": article_id,
                "title": title,
                "url": url,
                "match": "sentence opening",
                "place": rank[0],
                "sentence": index,
            }
    return None


def aligned(sentence, prompt):
    """``sentence`` with its opening words written as the prompt writes them (capitals, spacing)."""
    end = [match.end() for match in _WORD.finditer(sentence)][len(lowered(prompt)) - 1]
    rest, head = sentence[end:], prompt.rstrip()
    if head[-1:] in ",;:" and rest[:1] in ",;:":
        rest = rest[1:]
    if not rest.startswith((" ", ",", ";", ":", ".")):
        rest = " " + rest
    return head + rest

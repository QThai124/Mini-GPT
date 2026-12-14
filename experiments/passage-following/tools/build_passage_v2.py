"""Examples for continuing a prompt after the opening of its subject's Wikipedia article, second design.

The app (``inference.grounding``) puts the opening passage of the subject's article and a blank line before the
prompt. Each example gives that same context (the passage fitted as the app fits it for that prompt), a prompt
about the article's subject and a response that the passage supports: words of one sentence of the passage, in
order, without its parenthesized asides, ending at the sentence end or at a clause boundary.

Kinds (<name> is the title without a trailing parenthesis):
- ``definition``: "<name> là"; the rest of the first sentence after its defining "là";
- ``direction``: "<name> là" and the first one to three words of that rest; the remainder;
- ``clause``: <name> and the first one to three words of a later clause of the first sentence that starts
  with a verb ("…, nằm ở phía bắc …" gives "<name> nằm ở" → " phía bắc …."); the remainder of the clause;
- ``relation``: <name> and the first one to three words of a later sentence whose subject is the name, a
  pronoun ("Ông", "Bà", "Cô", "Anh", "Nó", "Chúng", "Họ") or the head noun of the definition ("Thành phố có
  …" after "… là một thành phố …"); the remainder;
- ``restate``: a later sentence "Đây là …" or "<pronoun> là …": "<name> là" and its first one to three
  words; the remainder.
Nothing is taken from inside parentheses, so a birth date given only there ("(sinh ngày … năm 1947)") is in
no response. A response longer than SOFT_LIMIT tokens is cut at the last allowed boundary within the limit
(before a clause about the subject, or at a comma that is not inside a list of short items, see cut_allowed)
and closed with a full stop; without such a boundary it is kept whole up to the app's limit, else dropped.

Splits: ``train`` from articles of --train-split (their text is already training text), ``val`` from
articles outside every split and every exclusion, and ``holdout-ids.json``: further such articles, listed
by id only and kept for a later closed test.

    python build_passage_v2.py build --index DIR --tokenizer-manifest FILE --train-split FILE --output DIR
        [--exclude-ids FILE ...] [--exclude-split FILE ...] [--val-articles N] [--holdout-articles N]
        [--seed S] [--workers N]
    python build_passage_v2.py audit --data DIR [--exclude-ids FILE ...] [--exclude-split FILE ...]
"""
import argparse
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import random
import re
import sqlite3

from data.vi_tokenizer import SPECIAL_TOKENS, load_text_tokenizer
from inference.defaults import app_settings
from inference.grounding import Grounding, generation_budget, strip_parentheses, subject_candidates
from inference.retrieval import DISAMBIGUATION, written
from train.common import file_hash, read_json, write_json

CONTEXT_LENGTH = 256
SOFT_LIMIT = 40          # tokens of a response before it is cut at a clause boundary
MIN_RESPONSE_WORDS = 3
MIN_OPENING_WORDS = 40
MAX_RELATIONS = 2
_PARENTHESIS_END = re.compile(r"\s*\([^()]*\)$")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_COPULA = re.compile(r" là(?!\w)")
_WORD = re.compile(r"\S+")
_DIGIT = re.compile(r"\d")
_BOUNDARY = re.compile(r"[,;]\s+|\s+(?=và\s)")
_ITEM_END = re.compile(r"[,;]\s+|\s+và\s|\s+hoặc\s|\s+hay\s")
_ENUMERATION = re.compile(r"(?<!\w)(?:giữa|gồm)(?!\w)")
MIN_SEGMENT_WORDS = 5    # a part after a comma with fewer words is taken for an item of a list
MIN_CUT_WORDS = 6        # a response cut short keeps at least this many words
_BRACKET = re.compile(r"[()\[\]{}]")  # left by nested or unbalanced parentheses
PRONOUNS = ("Ông", "Bà", "Cô", "Anh", "Nó", "Chúng", "Họ")
# The word before "là" in naming phrases ("còn được gọi là", "chính thức là", "tức là", "gọi tắt là").
NAMING_WORDS = {"gọi", "thức", "tức", "tắt", "gọn", "khác", "đủ", "nghĩa", "danh", "đọc", "âm", "hiệu", "biến",
                "tên", "anh", "việt", "pháp", "latinh", "hán", "sinh"}
# Words before "là" that qualify it: "từng là", "vốn là", "được coi là", "có thể là", "không phải là".
QUALIFIERS = {"từng", "vốn", "nguyên", "hiện", "sẽ", "không", "chưa", "đã", "cũng", "vẫn", "còn", "coi", "xem",
              "cho", "thể", "phải", "đều", "chỉ", "như", "vừa", "sắp", "đang", "mới"}
# How a clause that states something about the sentence's subject may begin.
CLAUSE_VERBS = {"là", "được", "có", "thuộc", "nằm", "từng", "đã", "cách", "do", "gồm", "thường", "hiện", "giáp",
                "chuyên", "giữ", "đạt", "giành", "đoạt", "chảy", "chiếm"}
CLAUSE_PHRASES = {"bao gồm", "tọa lạc", "toạ lạc", "nổi tiếng", "trực thuộc", "hoạt động", "ra mắt", "ra đời",
                  "trở thành", "sử dụng", "phát hành", "diễn ra", "bắt đầu", "bắt nguồn", "kết thúc", "phân bố",
                  "kéo dài", "xảy ra", "tồn tại", "phục vụ", "thành lập", "dẫn đến", "tham gia", "giành được",
                  "đạt được", "thi đấu", "làm việc", "sinh sống", "mang tên", "lấy tên", "đóng vai"}
CLAUSE_LINKS = ("và ", "đồng thời ", "cũng ")
# Words after "Ông", "Cô", "Anh", "Họ" … that continue a noun phrase instead of opening a predicate
# ("Anh giáo", "Cô gái", "Ông nội", "Họ này", "Chúng tôi").
PRONOUN_STOP = {"giáo", "em", "hùng", "gái", "bé", "con", "chủ", "nội", "ngoại", "hàng", "này", "đó", "kia", "ta",
                "tôi", "quốc", "ngữ", "văn", "lão", "cụ", "trai", "chị", "ấy", "mình", "nó", "và", "hay", "hoặc"}
# Head nouns of a definition that a later sentence may use as its subject ("Thành phố có …", "Loài này …").
HEAD_NOUNS = ("thành phố", "thị trấn", "thị xã", "tỉnh", "huyện", "quận", "xã", "làng", "bang", "vùng", "quốc gia",
              "hòn đảo", "đảo", "con sông", "sông", "dãy núi", "núi", "hồ", "bộ phim", "phim", "album", "bài hát",
              "ca khúc", "cuốn sách", "tiểu thuyết", "tác phẩm", "trò chơi", "công ty", "tập đoàn", "trường",
              "đội", "câu lạc bộ", "loài", "chi", "giải đấu", "trận đánh", "chiến dịch", "tổ chức", "sân bay",
              "nhà ga", "con tàu", "ngôi chùa", "chùa", "đền", "nhà thờ", "cây cầu", "khu bảo tồn", "vườn quốc gia")


def base_name(title):
    """The title without a trailing parenthesis: "Messi" for "Messi (phim 2014)"."""
    return _PARENTHESIS_END.sub("", title).strip()


def sentences(text):
    return [s for s in _SENTENCE_END.split(text.strip()) if s]


def split_words(text, count):
    """(the first ``count`` words of ``text``, the rest with its leading space); None if fewer than
    MIN_RESPONSE_WORDS words would remain or a given word holds a digit."""
    matches = list(_WORD.finditer(text))
    if count < 1 or len(matches) < count + MIN_RESPONSE_WORDS:
        return None
    end = matches[count - 1].end()
    if _DIGIT.search(text[:end]):
        return None
    return text[:end], text[end:]


def clause_start(text):
    """``text`` without a leading link word if it begins like a clause about the subject, else None."""
    for link in CLAUSE_LINKS:
        if text.startswith(link):
            text = text[len(link):]
            break
    words = text.split()
    if not words:
        return None
    if words[0] in CLAUSE_VERBS or " ".join(words[:2]) in CLAUSE_PHRASES:
        return text
    return None


def boundaries(text):
    """[(end of the part before, start of the part after)] for every comma, semicolon and "và" of ``text``."""
    return [(m.start(), m.end()) for m in _BOUNDARY.finditer(text)]


def cut_allowed(text, end, start):
    """Whether ``text`` may end at the boundary (end, start) and still say something the whole text says.

    Allowed before a clause about the subject ("…, nằm ở …", "… và là …"). Also allowed at a comma or
    semicolon, unless the cut could change what a list says: the part after it is a short item ("A, B và C"),
    or an item that shares its complement with the items before ("chính trị, xã hội, nghề nghiệp của …"),
    or the part before it opened an enumeration with "giữa" or "gồm" ("giữa A, B và C").
    """
    tail = text[start:]
    if clause_start(tail) is not None:
        return True
    if text[end] not in ",;" or _ENUMERATION.search(text[:end]):
        return False
    item = _ITEM_END.split(tail, maxsplit=1)[0].split()
    return len(item) >= MIN_SEGMENT_WORDS and "của" not in item[1:4]


def is_closed(text):
    """Whether ``text`` ends at a sentence end (a stop inside a closing quotation mark counts)."""
    return text.rstrip().rstrip("\"'”’»").endswith((".", "!", "?", "…"))


def closed(text):
    """``text`` ending in one full stop (a stop inside a closing quotation mark counts)."""
    text = text.rstrip(" ,;:")
    if text.endswith("..") and not text.endswith("..."):
        text = text.rstrip(".") + "."
    return text if is_closed(text) else text + "."


def ends_in_abbreviation(text):
    """Whether ``text`` stops at an initial or a short abbreviation ("… William H.", "… TP."), where the
    sentence splitter cut a sentence in two."""
    words = text.split()
    return bool(words) and re.fullmatch(r"[A-ZĐ][A-Za-zđ]{0,2}\.", words[-1]) is not None


def shorten(rest, count):
    """``rest`` (the response text, leading space kept) within the token limits: whole if at most SOFT_LIMIT
    tokens; else cut before its last clause within SOFT_LIMIT tokens; else whole if the app can still write
    it; else None. ``count`` gives the number of tokens of a text."""
    limit = app_settings(CONTEXT_LENGTH).max_new_tokens - 1
    if count(rest) <= SOFT_LIMIT:
        return rest
    best = None
    for end, start in boundaries(rest):
        kept = closed(rest[:end])
        if not cut_allowed(rest, end, start) or len(_WORD.findall(kept)) < MIN_CUT_WORDS:
            continue
        if count(kept) <= SOFT_LIMIT:
            best = kept
    if best is not None:
        return best
    return rest if count(rest) <= limit else None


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
    apposition = clean[len(name):].lstrip().startswith(",")
    for match in _COPULA.finditer(clean, len(name)):
        before = clean[:match.start()]
        words = before.split()
        last = written(words[-1].strip(",;:")) if words else ""
        if apposition:
            if not before.rstrip().endswith(","):
                continue
        elif last in NAMING_WORDS:
            continue
        elif last in QUALIFIERS:
            return clean, None
        return clean, clean[match.end():]
    return clean, None


def clauses(rest):
    """Later clauses of ``rest`` that begin like a clause about the subject, each up to the next such clause."""
    marks = [(end, start) for end, start in boundaries(rest) if rest[end] in ",;" or rest[start:].startswith("và là ")]
    starts = [(end, start) for end, start in marks if clause_start(rest[start:]) is not None]
    found = []
    for position, (_, start) in enumerate(starts):
        stop = starts[position + 1][0] if position + 1 < len(starts) else len(rest)
        text = clause_start(rest[start:stop])
        if text and len(_WORD.findall(text)) >= MIN_RESPONSE_WORDS + 1:
            found.append(closed(text))
    return found


def head_noun(rest):
    """The head noun of a definition ("thành phố" in " một thành phố ở …"), if it is a known one."""
    words = written(rest).split()[:6]
    text = " ".join(words)
    for noun in HEAD_NOUNS:
        if re.search(rf"(?<!\w){re.escape(noun)}(?!\w)", text):
            return noun
    return None


def _predicate(rest):
    """Whether ``rest`` starts with a lowercase word that can open a predicate after a pronoun."""
    words = rest.split()
    return bool(words) and words[0][0].isalpha() and words[0][0].islower() and words[0] not in PRONOUN_STOP


def later_subject(sentence, name, noun):
    """(the sentence's text after its subject, whether the subject was named) when ``sentence`` is about the
    article's subject: it starts with the name, with a pronoun followed by a predicate ("Ông sinh …", not "Ông
    nội …"), or with the definition's head noun followed by "này"/"đó" or by a clause verb ("Thành phố có …",
    not "Thành phố lớn nhất …"); else None."""
    if sentence.startswith(name + " "):
        return sentence[len(name) + 1:], True
    for pronoun in PRONOUNS:
        if sentence.startswith(pronoun + " "):
            rest = sentence[len(pronoun) + 1:]
            for extra in ("ấy ", "ta "):
                if rest.startswith(extra):
                    rest = rest[len(extra):]
            return (rest, False) if _predicate(rest) else None
    if noun is not None:
        head = noun[0].upper() + noun[1:]
        if sentence.startswith(head + " "):
            rest = sentence[len(head) + 1:]
            for extra in ("này ", "đó "):
                if rest.startswith(extra):
                    rest = rest[len(extra):]
                    return (rest, False) if _predicate(rest) else None
            link = clause_start(rest)
            return (link, False) if link is not None else None
    return None


def candidates(title, opening, rng, count):
    """[(kind, prompt, response, sentence index)] for one article, before fitting the passage."""
    name = base_name(title)
    parts = sentences(opening)
    if not name or not parts:
        return []
    found = []
    clean, rest = definition_rest(name, parts[0])
    noun = None
    if rest is not None and len(_WORD.findall(rest)) >= MIN_RESPONSE_WORDS:
        noun = head_noun(rest)
        short = shorten(rest, count)
        if short is not None:
            found.append(("definition", f"{name} là", short, 0))
            cut = split_words(short.lstrip(), rng.randint(1, 3))
            if cut:
                found.append(("direction", f"{name} là {cut[0]}", cut[1], 0))
        options = clauses(rest)
        if options:
            text = rng.choice(options)
            verb = "là " if text.startswith("là ") else ""  # "<name> là" alone is the definition's prompt
            cut = split_words(text[len(verb):], rng.randint(1, 3))
            if cut:
                response = shorten(cut[1], count)
                if response is not None:
                    found.append(("clause", f"{name} {verb}{cut[0]}", response, 0))
    if clean is None:
        return found
    relations = 0
    for position, sentence in enumerate(parts[1:], 1):
        if relations >= MAX_RELATIONS:
            break
        sentence = strip_parentheses(sentence)
        if sentence.startswith("Đây là "):
            subject = (sentence[len("Đây "):], False)
        else:
            subject = later_subject(sentence, name, noun)
        if subject is None:
            continue
        text, named = subject
        words = _WORD.findall(text)
        if len(words) < MIN_RESPONSE_WORDS + 1:
            continue
        if written(words[0]) == "là":
            if named:
                continue  # a second "<name> là …" would compete with the definition
            cut = split_words(text[len(words[0]):].lstrip(), rng.randint(1, 3))
            kind, prompt = "restate", cut and f"{name} là {cut[0]}"
        else:
            cut = split_words(text, rng.randint(1, 3))
            kind, prompt = "relation", cut and f"{name} {cut[0]}"
        if not cut:
            continue
        response = shorten(cut[1], count)
        if response is None or len(_WORD.findall(response)) < MIN_RESPONSE_WORDS:
            continue
        found.append((kind, prompt, response, position))
        relations += 1
    return [(kind, prompt, closed(response), position) for kind, prompt, response, position in found
            if not ends_in_abbreviation(response) and not _BRACKET.search(prompt + response)]


class _OneArticle:
    """A search that knows one article and finds it by its title or base title, as an exact lookup would."""

    def __init__(self, record, meta):
        self.record, self.meta = record, meta
        self.keys = {written(record["title"]), written(base_name(record["title"]))}

    def article(self, name, *, accented=None):
        return self.record if written(name) in self.keys else None


def supported(response, sentence):
    """Whether the words of ``response`` are words of ``sentence`` in order (a final full stop aside)."""
    words = _WORD.findall(response)
    if words and words[-1].endswith(".") and not sentence.rstrip().endswith(words[-1]):
        words[-1] = words[-1].rstrip(".")
        if not words[-1]:
            words.pop()
    position = 0
    source = _WORD.findall(sentence)
    for word in words:
        while position < len(source) and source[position].strip(",;:") != word.strip(",;:"):
            position += 1
        if position == len(source):
            return False
        position += 1
    return True


_STATE = {}


def _start(index_meta, tokenizer_path, tokenizer_sha256):
    _STATE["meta"] = index_meta
    _STATE["tokenizer"] = load_text_tokenizer(tokenizer_path, expected_sha256=tokenizer_sha256)
    _STATE["settings"] = app_settings(CONTEXT_LENGTH)


def examples_for(job):
    """The examples of one article: [{kind, context, prompt, response}], context as the app builds it."""
    article_id, title, url, body, seed = job
    tokenizer, settings, meta = _STATE["tokenizer"], _STATE["settings"], _STATE["meta"]
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    rng = random.Random(f"{seed}:{article_id}")
    record = {"article_id": article_id, "title": title, "url": url, "excerpt": body, "match": "title"}
    grounding = Grounding(search=_OneArticle(record, meta))
    parts = sentences(body)
    rows = []
    for kind, prompt, response, position in candidates(title, body, rng, count):
        if not subject_candidates(prompt):
            continue  # the app would not look anything up for this prompt
        context, source = grounding.context(prompt, tokenizer, generation_budget(tokenizer, prompt, settings))
        if context is None or source["article_id"] != article_id:
            continue
        if parts[position] not in source["passage"]:
            continue  # the sentence the response comes from was not fitted into the passage
        if not supported(response, strip_parentheses(parts[position])):
            continue
        if count(response) + 1 > settings.max_new_tokens:
            continue
        total = 1 + count(context) + count(prompt) + count(response) + 1
        if total > CONTEXT_LENGTH:
            continue
        rows.append({"id": f"{article_id}-{kind}-{len(rows)}", "article_id": article_id, "title": title,
                     "kind": kind, "context": context, "prompt": prompt, "response": response})
    return article_id, rows


def collect_ids(path, key):
    """Every value of ``key`` at any depth of a JSON or JSONL file."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        items = [json.loads(text)]
    except json.JSONDecodeError:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    found, stack = set(), items
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if isinstance(item.get(key), str):
                found.add(item[key])
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def split_ids(path):
    """The article ids of a split file (one JSON article per line), read without keeping the text."""
    found = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                found.add(json.loads(line)["id"])
    return found


def openings(index):
    """(article_id, title, url, opening passage) of every article of the reference index, by article id."""
    connection = sqlite3.connect(f"file:{Path(index) / 'knowledge.sqlite'}?mode=ro", uri=True)
    try:
        return connection.execute("SELECT a.article_id, p.title, p.url, p.body FROM articles a "
                                  "JOIN passages p ON p.rowid = a.first_passage ORDER BY a.article_id").fetchall()
    finally:
        connection.close()


def excluded_ids(exclude_ids, exclude_split):
    excluded = {}
    for path in exclude_ids:
        excluded[Path(path).as_posix()] = collect_ids(path, "article_id")
    for path in exclude_split:
        excluded[Path(path).as_posix()] = split_ids(path)
    return excluded


def build(args):
    output, index = args.output, args.index
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    meta = read_json(index / "index.json")
    if file_hash(index / "knowledge.sqlite") != meta["database_sha256"]:
        raise ValueError("Reference index checksum differs from index.json")
    spec = read_json(args.tokenizer_manifest)["tokenizer"]
    tokenizer_path = Path(spec["file"])
    excluded = excluded_ids(args.exclude_ids, args.exclude_split)
    blocked = set().union(*excluded.values()) if excluded else set()
    train_ids = split_ids(args.train_split)
    eligible = [r for r in openings(index)
                if r[0] not in blocked and not r[1].endswith(DISAMBIGUATION)
                and len(sentences(r[3])) >= 1 and len(_WORD.findall(r[3])) >= MIN_OPENING_WORDS]
    inside = [r for r in eligible if r[0] in train_ids]
    outside = [r for r in eligible if r[0] not in train_ids]
    rng = random.Random(args.seed)
    rng.shuffle(outside)
    with multiprocessing.Pool(args.workers, initializer=_start,
                              initargs=(meta, tokenizer_path.as_posix(), spec["sha256"])) as pool:
        train_rows = [rows for _, rows in pool.imap(examples_for, [(*r, args.seed) for r in inside], chunksize=200)]
        val_rows, used, position = [], 0, 0
        while used < args.val_articles and position < len(outside):
            chunk = outside[position:position + 4 * (args.val_articles - used)]
            position += len(chunk)
            for index_in_chunk, (_, rows) in enumerate(pool.imap(examples_for, [(*r, args.seed) for r in chunk],
                                                                  chunksize=100)):
                if rows and used < args.val_articles:
                    val_rows.append(rows)
                    used += 1
                    last = position - len(chunk) + index_in_chunk
            if used >= args.val_articles:
                position = last + 1
    holdout = [r[0] for r in outside[position:position + args.holdout_articles]]
    splits = {"train": [row for rows in train_rows for row in rows], "val": [row for rows in val_rows for row in rows]}
    articles = {"train": sum(bool(rows) for rows in train_rows), "val": len(val_rows)}
    output.mkdir(parents=True)
    tokenizer = load_text_tokenizer(tokenizer_path, expected_sha256=spec["sha256"])
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    files = {}
    for split, rows in splits.items():
        path = output / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        kinds = {}
        for row in rows:
            kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        files[split] = {"file": path.as_posix(), "sha256": file_hash(path), "examples": len(rows),
                        "articles": articles[split], "kinds": dict(sorted(kinds.items())),
                        "expected_targets_with_eos": sum(count(r["response"]) + 1 for r in rows)}
    write_json(output / "holdout-ids.json", {"note": "articles outside every split and exclusion, after the val "
                                             "articles in the shuffled order; ids only, kept for a closed test",
                                             "article_ids": holdout})
    manifest = {
        "version": output.name,
        "task": "passage_following",
        "tokenizer": spec,
        "batch_contract": {"context_length": CONTEXT_LENGTH, "target_ignore_index": -100},
        "special_token_ids": {k: tokenizer.token_to_id(k) for k in SPECIAL_TOKENS},
        "split": {"files": files},
        "holdout": {"file": (output / "holdout-ids.json").as_posix(), "sha256": file_hash(output / "holdout-ids.json"),
                    "articles": len(holdout)},
        "source": {"index": index.as_posix(), "database_sha256": meta["database_sha256"],
                   "corpus_date": meta.get("corpus_date"), "train_split": Path(args.train_split).as_posix(),
                   "train_split_sha256": file_hash(args.train_split)},
        "design": {
            "created": datetime.now(timezone.utc).isoformat(),
            "format": "tokens: <bos>, context (passage fitted by inference.grounding for app_settings(256) and a "
                      "blank line, encoded together), prompt, response, <eos>; loss on response and <eos> only",
            "kinds": ["definition", "direction", "clause", "relation", "restate"],
            "soft_limit_tokens": SOFT_LIMIT,
            "selection": f"articles of the index, not disambiguation pages, opening of at least {MIN_OPENING_WORDS} "
                         f"words, not excluded; train: every such article of the training split; the others "
                         f"shuffled with seed {args.seed}: the first {args.val_articles} with an example are val, "
                         f"the next {args.holdout_articles} are the holdout ids",
            "eligible_articles": len(eligible), "eligible_in_train_split": len(inside),
            "excluded": {name: len(ids) for name, ids in excluded.items()},
            "excluded_files_sha256": {name: file_hash(name) for name in excluded},
            "excluded_articles": len(blocked),
            "builder_sha256": file_hash(__file__),
        },
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"split": files, "holdout": len(holdout), "eligible": len(eligible),
                      "eligible_in_train_split": len(inside)}, ensure_ascii=False, indent=1))


def audit(args):
    """Checks of the written files: checksums, ids, exclusions, layout and support of every response."""
    manifest = read_json(args.data / "manifest.json")
    spec = manifest["tokenizer"]
    tokenizer = load_text_tokenizer(spec["file"], expected_sha256=spec["sha256"])
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    blocked = set().union(*excluded_ids(args.exclude_ids, args.exclude_split).values())
    train_ids = split_ids(manifest["source"]["train_split"])
    holdout = set(read_json(args.data / "holdout-ids.json")["article_ids"])
    seen, report = {}, {"problems": []}
    limit = app_settings(CONTEXT_LENGTH).max_new_tokens
    for split, record in manifest["split"]["files"].items():
        path = args.data / f"{split}.jsonl"
        if file_hash(path) != record["sha256"]:
            report["problems"].append(f"{split}: checksum differs")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        ids = {r["article_id"] for r in rows}
        seen[split] = ids
        lengths = [count(r["response"]) + 1 for r in rows]
        totals = [1 + count(r["context"]) + count(r["prompt"]) + n for r, n in zip(rows, lengths)]
        report[split] = {
            "examples": len(rows), "articles": len(ids), "in_exclusions": len(ids & blocked),
            "in_train_split": len(ids & train_ids), "in_holdout": len(ids & holdout),
            "context_without_blank_line": sum(not r["context"].endswith("\n\n") for r in rows),
            "response_with_parenthesis": sum("(" in r["response"] or ")" in r["response"] for r in rows),
            "response_not_closed": sum(not is_closed(r["response"]) for r in rows),
            "response_over_app_limit": sum(n > limit for n in lengths),
            "response_over_soft_limit": sum(n - 1 > SOFT_LIMIT for n in lengths),
            "sequence_over_context": sum(t > CONTEXT_LENGTH for t in totals),
            "prompt_not_looked_up": sum(not subject_candidates(r["prompt"]) for r in rows),
            "response_tokens_mean": sum(lengths) / len(lengths), "sequence_tokens_mean": sum(totals) / len(totals),
            "verbatim_in_passage": sum(r["response"].strip().rstrip(".") in r["context"] for r in rows) / len(rows),
        }
    report["train_val_overlap"] = len(seen["train"] & seen["val"])
    report["holdout_in_exclusions"] = len(holdout & blocked)
    report["holdout_in_train_split"] = len(holdout & train_ids)
    report["val_in_train_split"] = report["val"]["in_train_split"]
    report["train_outside_train_split"] = report["train"]["articles"] - report["train"]["in_train_split"]
    bad = (report["train_val_overlap"] or report["holdout_in_exclusions"] or report["holdout_in_train_split"]
           or report["val_in_train_split"] or report["train_outside_train_split"]
           or any(report[s][k] for s in ("train", "val") for k in (
               "in_exclusions", "in_holdout", "context_without_blank_line", "response_with_parenthesis",
               "response_not_closed", "response_over_app_limit", "sequence_over_context", "prompt_not_looked_up")))
    report["ok"] = not bad and not report["problems"]
    write_json(args.data / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))


def preview(args):
    """Print the examples of a few training-split articles and counts over a larger sample. Nothing is written."""
    meta = read_json(args.index / "index.json")
    spec = read_json(args.tokenizer_manifest)["tokenizer"]
    blocked = set().union(*excluded_ids(args.exclude_ids, args.exclude_split).values())
    train_ids = split_ids(args.train_split)
    rows = [r for r in openings(args.index) if r[0] in train_ids and r[0] not in blocked
            and not r[1].endswith(DISAMBIGUATION) and len(_WORD.findall(r[3])) >= MIN_OPENING_WORDS]
    random.Random(args.seed).shuffle(rows)
    _start(meta, Path(spec["file"]).as_posix(), spec["sha256"])
    kinds, with_example, shown = {}, 0, 0
    for row in rows[:args.sample]:
        _, examples = examples_for((*row, args.seed))
        with_example += bool(examples)
        for example in examples:
            kinds[example["kind"]] = kinds.get(example["kind"], 0) + 1
        if examples and shown < args.show:
            shown += 1
            print("=" * 100)
            print("PASSAGE:", examples[0]["context"].strip()[:700])
            for example in examples:
                print(f"  [{example['kind']}] {example['prompt']} ||{example['response']}")
    print(json.dumps({"articles": min(len(rows), args.sample), "with_example": with_example, "kinds": kinds,
                      "eligible_in_train_split": len(rows)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="task", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--tokenizer-manifest", type=Path, required=True)
    p.add_argument("--train-split", type=Path, required=True)
    p.add_argument("--exclude-ids", nargs="*", default=[])
    p.add_argument("--exclude-split", nargs="*", default=[])
    p.add_argument("--sample", type=int, default=2000)
    p.add_argument("--show", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("build")
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--tokenizer-manifest", type=Path, required=True)
    p.add_argument("--train-split", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude-ids", nargs="*", default=[], help="JSON/JSONL files; every article_id is left out")
    p.add_argument("--exclude-split", nargs="*", default=[], help="article split files; every id is left out")
    p.add_argument("--val-articles", type=int, default=1000)
    p.add_argument("--holdout-articles", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("audit")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--exclude-ids", nargs="*", default=[])
    p.add_argument("--exclude-split", nargs="*", default=[])
    args = parser.parse_args()
    {"build": build, "audit": audit, "preview": preview}[args.task](args)


if __name__ == "__main__":
    main()

"""Trial copy of scripts/prepare_reference_corpus.py that keeps an article's opening sentence.

    prepare_reference_corpus_lead.py --shards DIR --old ARTICLES.jsonl --output NEW_DIR

The original builder drops every paragraph under 120 characters. That removes section headings, and also the
one-sentence opening of many articles ("Lào Cai là một tỉnh vùng cao biên giới thuộc vùng Tây Bắc Bộ, Việt
Nam."), so the stored passage starts at a later paragraph and never says what the subject is. This copy keeps
the original rules and adds five:

1. Opening sentences. Paragraphs in front of the first kept paragraph that the length rule dropped are put
   back, joined to that paragraph with spaces, when each is a whole sentence of prose (``sentence``). The run
   starts at the article's first paragraph, or after captions and hatnotes; it ends at the first paragraph that
   is not such a sentence (a section heading, for instance). After a heading or another plain paragraph a run
   may still start, but only with a definition (``defines``), and not after a paragraph ending in ":" (the
   entries of a disambiguation list). After template residue it starts only with a sentence that holds "là",
   and nothing is put back from inside a template that opens in one paragraph and closes in a later one
   ("{{Thông tin …" up to its "}}"; ``open_templates``).
2. Long opening definitions. A paragraph of 120 characters or more that only the share-of-letters rule dropped
   (dates and foreign scripts in a biography's first sentence) is put back the same way when it is a definition
   and has at least 0.45 letters.
3. Captions, hatnotes and templates in front. A paragraph in front that is an image caption ("nhỏ|300px|…"), a
   hatnote ("Bài này viết về …, xem …") or template residue ("…|image=…|width=200", a paragraph inside an open
   template) is not kept as the opening. When the article's own first sentence follows in the same paragraph
   (``own_sentence``, ``template_rest``), the paragraph is cut to start there; a paragraph the markup rule
   dropped for a template in it comes back without the template, and a template broken inside the opening
   sentence ("Beriev A-50 (tiếng Nga: Шмель}} (Shmel, …") is mended (``mend``).
4. Subject restored. An opening that starts with "là", "hay", a comma or a parenthesis lost its subject with a
   template the dump dropped ("{{nihongo|Kanji|漢字}}, còn gọi là …"); the article's name (``subject``) is put
   in front.
5. Markup residue. "}}" at the start of the opening and runs of apostrophes ("'''") in it are removed, and
   the single apostrophe that bold markup left after the name that opens the article ("Chung Hân Đồng' (sinh
   …"). An apostrophe after a digit stays (5', 9°23'50''), and so does one in an article whose title has an
   apostrophe (Rus', Laudato si').

An article needs 300 characters of text, as before; when the new text is shorter the old text stays. One case
is let through: the old opening was a caption, hatnote or template the new rules skip, and what is left is at
least 80 characters that open with a sentence holding "là" ("Malaclemys terrapin là một loài rùa trong họ
Emydidae. …" instead of the infobox's list of synonyms).

Only articles of the old corpus are written, in the old order; an article none of the rules touches gets the
same line as before. Writes NEW_DIR/articles.jsonl, changes.jsonl (one row per changed article), short.jsonl
(articles that kept the old text because the new one came out too short) and source.json.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from data.clean_vi_wikipedia import RESIDUAL_WIKI, clean_text
from data.prepare_expanded_dataset import END_SECTIONS, normalized, paragraphs

PAREN = re.compile(r"\s*[(（][^()（）]*[)）]")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
SENTENCE_END = re.compile(r"[.!][\"'”’»)\]]*$")
COPULA = re.compile(r"(?<!\w)là(?!\w)")
ENGLISH = re.compile(r"\b(?:the|is|are|was|were|there|its)\b", re.I)
# "Diện tích: 92 ha.", "1299: Osman I …", "2 = Khoang gian màng.": an entry of a list or a figure's legend.
LABEL = re.compile(r"[^.,;()（）]{1,30}:\s|\S{1,12}\s*=\s*\S")
# A template parameter left in the text: "…|image=Simvastatin.svg|width=200", "| tỉnh lỵ = thành phố Rạch Giá".
TEMPLATE = re.compile(r"\|\s*[^\W\d_][\w ]{2,24}=")
BALANCED = re.compile(r"\{\{[^{}]*\}\}")
# "Bài này nói về …", "Trang này liệt kê …": a sentence about the page, not about its subject.
META = re.compile(r"(?:Bài(?: viết)?|Trang|Mục từ) này\b")
# An image option between bars near the start: "nhỏ|300x300px|…", "thế=…|nhỏ|…", "phải|299x299px…".
IMAGE = re.compile(r"(?:^|\|)\s*(?:nhỏ|thumb|thumbnail|phải|trái|giữa|right|left|center|khung|frame|"
                   r"\d+(?:x\d+)?px)\s*\|")
SEE = r"(?:xin\s+|vui lòng\s+|hãy\s+|mời\s+)?xem\b(?!\s+(?:là|như|xét)\b)"
NAMED = r"xem\s+(?:bài\b|tại\b|thêm\b|trang\b|[A-ZĐ0-9\"“])"
HATNOTE_START = re.compile(
    r"(?:Bài (?:viết )?này (?:viết|nói|là) về\b.*?"
    r"(?i:\bxem\b|định hướng|nghĩa khác|còn có bài|bài khác|nhầm lẫn|(?:liệt kê|đề cập) tại)"
    r"|(?:Đối với|Về)\b[^.]{0,140}?[,;:–-]\s*" + SEE +
    r"|(?:Đối với|Về)\b[^.,]{0,140}?\s(?:xem\s*:|" + NAMED + r")"
    r"|Để (?:xem|biết|đọc|tìm hiểu)\b(?!\s+xét)[^.]{0,220}?[,;:]\s*(?:xin\s+|vui lòng\s+|hãy\s+|mời\s+)?(?:xem|đọc)\b"
    r"|(?:Xin\s+|Vui lòng\s+|Hãy\s+|Mời\s+)?[Xx]em\s+(?!xét\b)"
    r"|(?:Đừng|Không nên|Không|Tránh|Chớ) nhầm)", re.S)
HATNOTE_LOOSE = re.compile(r"(?:Đối với|Về)\b.*\b" + NAMED, re.S)  # for a short paragraph only
HATNOTE_ANY = re.compile(
    r"\(định hướng\)"
    r"|(?:chuyển|đổi|định) hướng\s+(?:đến|tới|về|ở|sang)\s+(?:đây|(?:trang|bài(?: viết)?|mục từ) này)"
    r"|dẫn\s+(?:đến|tới|về)\s+(?:đây|(?:trang|bài(?: viết)?) này)"
    r"|(?:[,;.:–-]\s*|\b(?:xin|vui lòng|hãy|mời)\s+)[Xx]em\b(?!\s+(?:là|như|xét)\b)"
    r"|\b[Xx]em\s+(?:thêm\s*)?(?::|(?:bài|tại|trang|mục)\b)")
SUBJECT_LOST = re.compile(r"(?:là|hay|hoặc|còn gọi là|còn được gọi là|tức là)\s|[,(]")
LEAD_PARAGRAPHS = 6
LEAD_CHARACTERS = 1000
SPAN = 200  # paragraphs a template may run over
# "…đến 1963.|group=lower-alpha": the parameters a note's template left in front of its closing braces.
PARAMETERS = re.compile(r"(?:\|[^|{}=]{1,30}=[^|{}]{0,60})+$")
# "Chung Hân Đồng' (sinh …", "\"Day By Day\"' là …": what is left of bold markup after the name.
STRAY_QUOTE = re.compile(r"(?<=[^\W\d]|[\"”)])'(?=\s*(?:[(,)]|(?:là|hay|hoặc)\b))")
APOSTROPHES = "'’ʼʻ‘ʹ′"


def head(title):
    """The start of an article's name in its first sentence: the title up to a trailing parenthesis or its
    first comma ("Quận Shelby" for "Quận Shelby, Illinois")."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", title).split(",")[0].strip() or title


def subject(title):
    """The name to put in front of a first sentence that lost it: the title without a trailing parenthesis, and
    without a place after its only comma ("Ōta" for "Ōta, Tokyo"; a list such as "Bộ Đất đai, Hạ tầng, Giao
    thông và Du lịch" stays whole)."""
    name = re.sub(r"\s*\([^()]*\)\s*$", "", title).strip() or title
    front, comma, tail = name.partition(",")
    tail = tail.strip()
    if (comma and front.strip() and "," not in tail and tail[:1].isupper() and len(tail.split()) <= 3
            and " và " not in f" {tail} "):
        name = front.strip()
    return name


def letters(paragraph):
    return sum(c.isalpha() for c in paragraph) / len(paragraph)


def kept(paragraph):
    """The original builder's paragraph rules."""
    return not (len(paragraph) < 120 or RESIDUAL_WIKI.search(paragraph) or paragraph.startswith(("|", "*", "#", "!"))
                or letters(paragraph) < 0.6)


def front_kind(paragraph, name):
    """"caption", "template" or "hatnote" for a paragraph that may be no prose of the article, else None. A
    hatnote sends the reader to another article; a paragraph that starts with the article's own name is one
    only when it is short and points elsewhere ("Xem bói là …" is none; "Nhuận … còn có nghĩa khác, xem
    Nhuận." is). A short sentence about the page itself ("Bài này nói về …") counts as one."""
    if IMAGE.search(paragraph[:300]):
        return "caption"
    if TEMPLATE.search(paragraph[:300]) or "{{" in paragraph or "}}" in paragraph:
        return "template"
    text = paragraph.lstrip("'\"“‘ ")
    if HATNOTE_START.match(text) and not text.casefold().startswith(name.casefold()):
        return "hatnote"
    short = len(paragraph) < 120 and (HATNOTE_ANY.search(text) or META.match(text) or HATNOTE_LOOSE.match(text))
    return "hatnote" if short else None


def mend(before, after):
    """Joins the two sides of a template broken inside an opening sentence. A parenthesis the template left
    open is dropped with what it holds ("Bắc Trung Quốc(北支那方面軍/ … gun}} là" gives "Bắc Trung Quốc là")
    unless the other side closes it ("Nin Xanh (Amharic: ዓባይ}}; chuyển tự: an-Nīl al-Āzraq) là")."""
    opened = []
    for index, char in enumerate(before):
        if char in "(（":
            opened.append(index)
        elif char in ")）" and opened:
            opened.pop()
    if opened:
        need = 1
        for char in SENTENCE.split(after)[0]:
            need += (char in "(（") - (char in ")）")
            if not need:
                break
        if need:
            before = before[:opened[-1]]
    before, after = before.rstrip(), after.lstrip()
    return before + ("" if not before or after[:1] in ",;:.)）" else " ") + after


def template_rest(paragraph, name, inside=False):
    """The prose of a paragraph that holds a template, or None. Whole templates ("{{…}}") are taken out. At a
    closing "}}" left without its opening: when it closes a template opened in an earlier paragraph
    (``inside``), when the paragraph starts as the rest of an infobox or when the article's name follows it,
    the text starts after it; when it breaks the opening sentence, the two sides are joined (``mend``);
    elsewhere only the braces go, with the parameters in front of them. When a whole template near the start held the name ("Thân vương
    {{nihongo|Shimazu Hisamitsu|…}}, còn gọi là …"), the part after it is returned, for the subject to be
    restored. The prose must be a paragraph the original rules keep, or open with a sentence that holds "là"."""
    text, previous = paragraph, None
    while previous != text:
        previous, text = text, BALANCED.sub("\0", text)
    first = text.find("\0")
    text = text.replace("\0", "")
    options = []
    if "}}" not in text:
        rest = text[first:].lstrip(" '\"“") if 0 <= first < 60 else ""
        if rest and not text.casefold().startswith(name.casefold()) and SUBJECT_LOST.match(rest):
            options.append(rest)
    for _ in range(8):
        at = text.find("}}")
        if at < 0:
            break
        before, after = text[:at], text[at + 2:]
        if (inside or after.lstrip(" '\"“").casefold().startswith(name.casefold())
                or before.lstrip().startswith("|") or TEMPLATE.search(before[:120]) or IMAGE.search(before[:300])):
            text = after
        elif len(before) < 200 and not SENTENCE.search(before):
            text = mend(before, after)
        else:
            text = PARAMETERS.sub("", before) + after
        inside = False
    options.append(text.strip())
    for option in options:
        if (option and option != paragraph and "}}" not in option and not RESIDUAL_WIKI.search(option)
                and not TEMPLATE.search(option[:300])
                and (kept(option) or COPULA.search(PAREN.sub("", SENTENCE.split(option)[0])))):
            return option
    return own_sentence(paragraph, name, "template")


def open_templates(items):
    """For each paragraph, whether it lies in a template that opened in an earlier paragraph and closes in
    this one or a later one, at most SPAN paragraphs on. An opening without its closing is not counted: the
    dump often keeps the first line of an infobox and nothing else of it."""
    inside, opened = [False] * len(items), []
    for index, paragraph in enumerate(items):
        for brace in re.findall(r"\{\{|\}\}", paragraph):
            if brace == "{{":
                opened.append(index)
            elif opened:
                start = opened.pop()
                if start < index <= start + SPAN:
                    inside[start + 1:index + 1] = [True] * (index - start)
    return inside


def own_sentence(paragraph, name, kind):
    """The rest of a caption or hatnote from the article's first sentence on, or None. The sentence starts where
    the article's name follows without a space ("…Arthur Rackham.Người cá (tiếng Anh: Mermen) hay …"); after a
    hatnote also where the name follows two spaces or starts a later sentence, and where a capital follows a
    full stop or parenthesis without a space ("…Margaret Brainard Hamilton.Margaret Heafield Hamilton (…) là").
    Its first sentence must hold "là" and be no hatnote itself."""
    body = paragraph[paragraph[:300].rfind("|") + 1:]
    places = set()
    for match in re.finditer(re.escape(name), body):
        at = match.start()
        if not at:
            continue
        glued = not body[at - 1].isspace() and body[at - 1] not in "([{“\"'‘|"
        if glued or (kind == "hatnote" and (body[at - 2:at].isspace() and at >= 2
                                            or re.search(r"[.!?]\s+$", body[:at]))):
            places.add(at)
    if kind == "hatnote":
        places.update(match.end() for match in re.finditer(r"(?<=\w\w)[.)]", body)
                      if body[match.end():match.end() + 1].isupper())
    for at in sorted(places):
        rest = body[at:]
        first = SENTENCE.split(rest)[0]
        if COPULA.search(PAREN.sub("", first)) and not HATNOTE_START.match(rest) and not HATNOTE_ANY.search(first):
            return rest
    return None


def defines(paragraph, name):
    """The first sentence holds "là" and starts with the article's name (parentheses set aside), or starts
    with "là" (the name was a template the dump dropped)."""
    first = PAREN.sub("", SENTENCE.split(paragraph)[0])
    return bool(COPULA.search(first)) and (first.casefold().startswith(name.casefold()) or first.startswith("là "))


def sentence(paragraph, name):
    """A whole sentence of Vietnamese prose: ends like one, at least four words (eight unless it holds "là"),
    not an entry of a list or legend, not a sentence left in English, not a few words trailing off ("…")."""
    words = paragraph.split()
    copula = bool(COPULA.search(paragraph))
    if len(words) < 4 or not SENTENCE_END.search(paragraph):
        return False
    if len(words) < 8 and (not copula or paragraph.endswith("...")):
        return False
    if not copula and ENGLISH.search(paragraph):
        return False
    return not (LABEL.match(paragraph) and not copula and not paragraph.casefold().startswith(name.casefold()))


def introduction(raw, title, trace=None):
    """The original introduction with the article's opening sentence in front; ``trace`` collects what changed."""
    cleaned, _ = clean_text(raw)
    name = head(title)
    trace = [] if trace is None else trace
    items = []
    for paragraph in paragraphs(cleaned):
        if normalized(paragraph).strip(" =:") in END_SECTIONS:
            break
        items.append(paragraph)
    chosen, lead = [], []
    collecting, plain_before, listing, residue, released = True, False, False, False, False
    for paragraph, templated in zip(items, open_templates(items)):
        # A definition of the subject is no line of an infobox: the template's real closing was lost.
        released = templated and (released or (not TEMPLATE.search(paragraph[:300]) and defines(paragraph, name)))
        inside = templated and not released
        kind = None if chosen else front_kind(paragraph, name)
        if kind:
            rest = (template_rest(paragraph, name, inside) if kind == "template"
                    else own_sentence(paragraph, name, kind))
            if rest is not None:
                trace.append((f"front {kind} cut", paragraph))
                paragraph, inside = rest, False
            elif kind != "template" or TEMPLATE.search(paragraph[:300]):
                if kept(paragraph):
                    trace.append((f"front {kind} skipped", paragraph))
                residue = residue or kind == "template"
                if lead:
                    collecting = False
                continue
        if inside and not chosen:
            if kept(paragraph):
                trace.append(("front template skipped", paragraph))
            residue = True
            if lead:
                collecting = False
            continue
        if kept(paragraph):
            chosen.append(paragraph)
            if len(chosen) >= 3 or sum(map(len, chosen)) >= 2500:
                break
            continue
        if chosen or not collecting:
            continue
        skippable = bool("|" in paragraph or RESIDUAL_WIKI.search(paragraph)
                         or paragraph.startswith(("*", "#", "!", "}")) or letters(paragraph) < 0.45)
        whole = not skippable and sentence(paragraph, name)
        if whole and residue and not lead and not COPULA.search(PAREN.sub("", SENTENCE.split(paragraph)[0])):
            whole = False  # after template residue: an infobox value reads like a sentence
        definition = whole and defines(paragraph, name)
        if whole and len(paragraph) >= 120:
            whole = definition  # dropped for its share of letters: only a definition comes back
        if whole and (lead or not plain_before or (definition and not listing)):
            trace.append(("long definition" if len(paragraph) >= 120 else "sentence, next in the run" if lead
                          else "definition after a plain paragraph" if plain_before else "opening sentence",
                          paragraph))
            lead.append(paragraph)
            if len(lead) >= LEAD_PARAGRAPHS or sum(map(len, lead)) >= LEAD_CHARACTERS:
                collecting = False
        elif lead:
            collecting = False
        elif skippable:
            residue = True
        else:
            plain_before = True
            listing = listing or paragraph.rstrip().endswith(":")
    if not chosen and not lead:
        return ""
    chosen[:1] = [" ".join(lead + chosen[:1])]
    opening = re.sub(r"(?<!\d)'{2,5}", "", re.sub(r"^(?:\}\}\s*)+", "", chosen[0])).lstrip()
    quote = STRAY_QUOTE.search(opening, 0, 100)
    if (quote and not any(mark in title for mark in APOSTROPHES)
            and not re.search(r"[',;:(（]|(?<!\w)là(?!\w)", opening[:quote.start()])):
        opening = opening[:quote.start()] + opening[quote.end():]
    if opening != chosen[0]:
        trace.append(("markup residue removed", chosen[0][:200]))
    if SUBJECT_LOST.match(opening) and not opening.casefold().startswith(name.casefold()):
        trace.append(("subject restored", opening[:200]))
        opening = subject(title) + ("" if opening.startswith(",") else " ") + opening
    chosen[0] = opening
    return "\n\n".join(chosen)


def one_shard(arguments):
    import pyarrow.parquet as pq
    shard, old, folder = arguments
    name = Path(shard).stem
    counts = Counter()
    with (Path(folder) / f"part-{name}.jsonl").open("w", encoding="utf-8", newline="\n") as output, \
            (Path(folder) / f"changes-{name}.jsonl").open("w", encoding="utf-8", newline="\n") as changes, \
            (Path(folder) / f"short-{name}.jsonl").open("w", encoding="utf-8", newline="\n") as short:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1024, columns=["id", "title", "url", "text"]):
            for row in batch.to_pylist():
                before = old.get(str(row["id"]))
                if before is None:
                    continue
                counts["articles"] += 1
                trace = []
                text = introduction(row["text"], row["title"], trace)
                first = PAREN.sub("", SENTENCE.split(text)[0])
                if (80 <= len(text) < 300 and COPULA.search(first)
                        and any(kind.endswith("skipped") for kind, _ in trace)):
                    counts["new text under 300 characters, used: the old opening was no prose"] += 1
                elif len(text) < 300:
                    counts["new text under 300 characters: old text kept"] += 1
                    short.write(json.dumps({"id": str(row["id"]), "title": row["title"], "new": text,
                                            "steps": [[kind, paragraph[:200]] for kind, paragraph in trace],
                                            "old": before[:240]}, ensure_ascii=False) + "\n")
                    text, trace = before, []
                if text == before:
                    counts["unchanged"] += 1
                    if trace:
                        counts["rule applied without changing the text"] += 1
                else:
                    counts["changed"] += 1
                    kinds = sorted({kind for kind, _ in trace})
                    if not kinds:
                        counts["changed without a rule (cleaning differs from the old corpus)"] += 1
                    for kind in kinds:
                        counts["changed: " + kind] += 1
                    counts["changed: old text is the end of the new one" if text.endswith(before)
                           else "changed: old text is not the end of the new one"] += 1
                    changes.write(json.dumps({"id": str(row["id"]), "title": row["title"], "kinds": kinds,
                                              "steps": [[kind, paragraph[:300]] for kind, paragraph in trace],
                                              "old": before[:240], "new": text[:480]}, ensure_ascii=False) + "\n")
                row["text"] = text
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return name, dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True, help="articles.jsonl of the corpus in use")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    old = {}
    with a.old.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            old[str(row["id"])] = row["text"]
    shards = sorted(a.shards.glob("*.parquet"))
    with Pool(len(shards)) as pool:
        parts = pool.map(one_shard, [(str(shard), old, str(a.output)) for shard in shards])
    counts = Counter()
    filename = a.output / "articles.jsonl"
    with filename.open("wb") as output, (a.output / "changes.jsonl").open("wb") as changes, \
            (a.output / "short.jsonl").open("wb") as short:
        for name, part in parts:
            counts.update(part)
            for target, prefix in ((output, "part"), (changes, "changes"), (short, "short")):
                piece = a.output / f"{prefix}-{name}.jsonl"
                target.write(piece.read_bytes())
                piece.unlink()
    with filename.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with a.old.open("rb") as stream:
        old_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = {"purpose": "reference_retrieval_only_not_model_training_or_evaluation",
            "source": json.loads((a.shards / "source.json").read_text()),
            "articles": counts["articles"], "old_articles": len(old), "old_sha256": old_digest,
            "extraction": "First three prose paragraphs, stop at reference sections; the article's opening "
                          "sentence is kept in front; captions and hatnotes in front are not; a lost subject "
                          "is restored from the title",
            "counts": dict(sorted(counts.items())), "sha256": digest}
    (a.output / "source.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta["counts"], ensure_ascii=False, indent=2))
    print("articles.jsonl", digest)


if __name__ == "__main__":
    main()

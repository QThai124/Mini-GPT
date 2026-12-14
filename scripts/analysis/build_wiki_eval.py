"""Build the encyclopedic evaluation set from the local Wikipedia reference database.

Two parts, both from the first sentence of Vietnamese Wikipedia articles:

* fact cloze: "<subject> <relation prompt>" followed by one of the answers of a
  balanced block. Each item's candidates are the gold answers of the items in
  its block, so a scorer that ignores the subject is right exactly once per
  block. Answers are copied from the source sentence, which is kept with its URL.
* continuation prompts "<title> là" in six topic groups, half of each group
  about Việt Nam where the database has enough such subjects.

Selection is deterministic: subjects mentioned by more other articles come
first, ties broken by SHA-256. Each subject is used once in the whole set.
Subjects listed in the exclusion file (title -> reason, filled in after reading
every item) are never used; a rebuild then promotes the next subjects in order.
The split into dev and test is stratified and fixed by SHA-256 order.

The database is opened read-only. The v3 training split is read only to report
how often each subject, answer and source sentence occurs in it.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
DATABASE = ROOT / "artifacts/knowledge/wiki-reference-v3-alias/knowledge.sqlite"
TRAIN = ROOT / "outputs/v3-expanded/splits/train.jsonl"
SPLIT_SALT = "wiki-eval-v1-split"

# Explicit uppercase letters: the range À-Ỹ also holds lowercase letters such as đ.
UPPER = "A-Z" + "".join(chr(c) for c in range(0xC0, 0x1F00) if chr(c).isalpha() and chr(c).isupper())
NAME = rf"[{UPPER}][\w\-]*(?: [{UPPER}][\w\-]*)*"

PERSON = re.compile(
    rf"^(?P<subj>{NAME})(?: \((?P<paren>[^)]*)\))? là (?:một )?(?P<occ>(?:nhà|nữ|cầu thủ|ca sĩ|diễn viên|"
    rf"nhạc sĩ|họa sĩ|chính khách|vận động viên|tướng|vua|hoàng đế|kiến trúc sư|đạo diễn)[^,.;()]*?) người "
    rf"(?P<nat>{NAME})"
)
CAPITAL = re.compile(
    rf"^(?P<subj>{NAME})(?: \([^)]*\))? là thủ đô(?: và (?:là )?thành phố (?:lớn|đông dân) nhất)? "
    rf"(?:của |nước |của nước )(?P<obj>{NAME})"
)
COUNTRY = re.compile(
    rf"^(?P<subj>{NAME})[^.]*? là (?:một )?quốc gia[^.]*?(?P<region>\b(?:Tây|Đông|Nam|Bắc|Trung|Đông Nam|"
    rf"Tây Nam|Đông Bắc|Tây Bắc)? ?(?:châu )?(?:Âu|Á|Phi|Mỹ|Đại Dương)\b|Trung Đông|Caribe)"
)
CITY = re.compile(
    rf"^(?P<subj>{NAME})(?: \([^)]*\))? là (?:một )?(?:thành phố|thủ phủ)[^.]*? (?:của|thuộc|ở|tại) "
    rf"(?:nước )?(?P<obj>{NAME})"
)
# Topic groups of the continuation prompts, read from the definition after the
# first " là " (outside parentheses); the matched word is the subject's kind.
SCIENCE = (
    r"hành tinh|ngôi sao|hằng tinh|nguyên tố|hợp chất|ngành khoa học|môn khoa học|lĩnh vực|hiện tượng|quá trình|"
    r"thiên thể|vệ tinh|khoáng vật"
)
NATURE = (
    r"đại dương|lục địa|dòng sông|con sông|sông|dãy núi|ngọn núi|núi|vịnh|hồ|quần đảo|hòn đảo|đảo(?! quốc)|"
    r"bán đảo|cao nguyên|sa mạc|hang động|hang"
)
GROUPS = {
    "city": r"thành phố|thủ đô|thủ phủ",
    "country": r"quốc gia|đảo quốc",
    "science": f"{SCIENCE}|{NATURE}",
    "history": r"cuộc chiến|chiến tranh|cuộc xung đột|trận|cuộc khởi nghĩa|triều đại|cuộc cách mạng|hiệp ước|"
    r"hiệp định|đế quốc|vương triều",
    "culture": r"lễ hội|ngày lễ|dịp lễ|tết|tổ chức|môn thể thao|tôn giáo|món ăn|nhạc cụ|bộ phim|tác phẩm|ngôn ngữ|"
    r"giải đấu|câu lạc bộ|loại hình|thể loại|môn võ|trang phục",
}
GROUPS = {name: re.compile(rf"^ là (?:một )?(?P<kind>{words})\b") for name, words in GROUPS.items()}
# Science prompts alternate between the sciences and nature, which is mentioned far more often.
FAMILY = {
    re.sub(r"\(.*\)", "", kind): family
    for family, words in (("science", SCIENCE), ("nature", NATURE))
    for kind in words.split("|")
}
PROMPT_GROUPS = ("person", "city", "country", "science", "history", "culture")
# A continuation subject must be mentioned by at least this many other articles.
MIN_PROMPT_POPULARITY = 5
KIND_ALIAS = {"đảo quốc": "quốc gia"}
# A subject that is also an administrative unit ("Côn Đảo ... cũng là đơn vị hành chính cấp huyện") is left out of
# the continuation prompts of other groups: the off-template check would count a correct continuation as wrong.
ADMINISTRATIVE = re.compile(
    r"\b(?:là|đồng thời là|cũng là) (?:một |1 )?(?:đơn vị hành chính cấp )?"
    r"(?:xã|phường|thị trấn|huyện|làng|thôn|ấp|tỉnh|quận|thị xã|tiểu bang|thành phố|đô thị)\b"
)
VIETNAM = re.compile(r"Việt Nam|Đại Việt|người Việt|nước Việt")
CONTINENTS = [" châu Âu", " châu Á", " châu Phi", " châu Mỹ", " châu Đại Dương"]
OCCUPATIONS = [
    "nhà vật lý",
    "nhà toán học",
    "nhà hóa học",
    "nhà sinh học",
    "nhà triết học",
    "nhà kinh tế học",
    "nhà văn",
    "nhà thơ",
    "nhà báo",
    "nhà soạn nhạc",
    "nhà thiên văn học",
    "nhà phát minh",
    "họa sĩ",
    "ca sĩ",
    "diễn viên",
    "nhạc sĩ",
    "đạo diễn",
    "kiến trúc sư",
    "cầu thủ bóng đá",
    "vận động viên",
    "chính khách",
    "tướng",
    "hoàng đế",
    "vua",
]
TRANSCONTINENTAL = {"Nga", "Thổ Nhĩ Kỳ", "Ai Cập", "Kazakhstan", "Azerbaijan", "Gruzia", "Indonesia", "Panama"}
# Answers that can both be true for one subject; never offer one as a distractor for the other.
OVERLAP = [
    {"Mỹ", "Hoa Kỳ"},
    {"Brasil", "Brazil"},
    {"Anh", "Scotland", "Wales", "Bắc Ireland", "Vương quốc Anh"},
    {"Trung Quốc", "Hồng Kông", "Đài Loan", "Hoa"},
    {"Séc", "Tiệp Khắc"},
    {"Nga", "Liên Xô"},
    {"Serbia", "Nam Tư"},
    {"Đức", "Tây Đức", "Đông Đức"},
    {"vận động viên", "cầu thủ bóng đá"},
    {"vua", "hoàng đế"},
    {"nhà văn", "nhà thơ"},
    {"nhạc sĩ", "nhà soạn nhạc"},
]
# First words of official names ("Cộng hòa ...", "Vương quốc ..."): a one-word capture is truncated.
TRUNCATED = {"Cộng", "Vương", "Liên", "Đế", "Quần", "Tiểu", "Đại", "Nhà"}
YEAR = re.compile(r"\b(1\d{3}|20[0-2]\d)\b")
OCCUPATION_AFTER_LA = re.compile(
    r"\blà (?:một )?(" + "|".join(sorted(map(re.escape, OCCUPATIONS), key=len, reverse=True)) + r")(?!\w)"
)
PRIOR = {
    "nationality": "Người này là một {occ} người",
    "occupation": "Người này là một",
    "birth_year": "Người này sinh năm",
    "capital": "Thành phố này là thủ đô của",
    "continent": "Quốc gia này là một quốc gia ở",
    "city_country": "Thành phố này là một thành phố của",
}
FREQUENCY_KIND = {
    "nationality": "name",
    "capital": "name",
    "city_country": "name",
    "occupation": "occupation",
    "birth_year": "year",
    "continent": None,
}
SOURCE_FIELDS = ("article_id", "title", "url", "sentence")


def h(*parts):
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def first_sentence(body):
    return unicodedata.normalize("NFC", re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0])


def without_parentheses(text):
    return re.sub(r"\([^)]*\)", "", text)


def overlapping(a, b):
    a, b = a.strip(), b.strip()
    return a == b or any(a in group and b in group for group in OVERLAP)


def continent(region):
    if "Âu" in region:
        return " châu Âu"
    if region.endswith("Á") or region == "Trung Đông":
        return " châu Á"
    if "Phi" in region:
        return " châu Phi"
    if "Mỹ" in region or region == "Caribe":
        return " châu Mỹ"
    if "Đại Dương" in region:
        return " châu Đại Dương"
    return None


def birth_year(paren):
    """The year of the first date in the parenthesis when it is a birth date; None if unclear.

    "26 tháng 1 năm 18805 tháng 4 năm 1964" (two dates run together) gives None.
    """
    if not paren:
        return None
    match = re.search(r"năm (\d+)", paren)
    if not match or len(match.group(1)) != 4 or not 1000 <= int(match.group(1)) <= 2010:
        return None
    if re.search(r"\b(?:mất|qua đời|chết)\b", paren[: match.start()]):
        return None
    return match.group(1)


def occupation_class(occ):
    occ = occ.removeprefix("nữ ").strip()
    for name in OCCUPATIONS:
        if occ == name or occ.startswith(name + " "):
            return name
    return None


def capitalized_runs(body):
    """Maximal runs of capitalised words; a one-word run at a sentence start is skipped.

    Only whole runs count, so "Thái Bình Dương" is not a mention of "Bình Dương".
    """
    runs, current, sentence_start = [], [], True
    for raw in body.split():
        word = raw.strip("()[]\"'“”‘’,;:.!?…")
        if word and word[0].isupper() and raw[0] not in "(\"'“‘[":
            current.append((word, sentence_start))
        else:
            if current:
                runs.append(current)
            current = []
        if current and raw[-1] in ",;:.!?…)\"”":
            runs.append(current)
            current = []
        sentence_start = raw[-1] in ".!?…"
    if current:
        runs.append(current)
    for run in runs:
        if len(run) == 1 and run[0][1]:
            continue
        yield " ".join(w for w, _ in run)


def diverse(ranked_items, count):
    """Take ``count`` items round-robin over families, and within a family over kinds, each in rank order.

    Without this the most mentioned subjects of a group are often all of one kind
    (three oceans, four dynasties of one period). Families and kinds come in the
    order of their best-ranked item; a kind outside FAMILY is its own family.
    """
    families = defaultdict(lambda: defaultdict(list))
    for item in ranked_items:
        families[FAMILY.get(item["kind"], item["kind"])][item["kind"]].append(item)
    families = [list(kinds.values()) for kinds in families.values()]
    turn = [0] * len(families)
    chosen = []
    while len(chosen) < count and any(any(kinds) for kinds in families):
        for f, kinds in enumerate(families):
            waiting = [queue for queue in kinds if queue]
            if waiting and len(chosen) < count:
                chosen.append(waiting[turn[f] % len(waiting)].pop(0))
                turn[f] += 1
    return chosen


def named_phrase(title):
    """A title of at most six words, a lowercase word among them, naming something ("Chiến tranh Việt Nam").

    Titles with only lowercase words after the first ("Bóng đá", "Phát triển")
    are common nouns: counting their phrase would measure word frequency.
    """
    words = title.split()
    return len(words) <= 6 and any(w[:1].islower() for w in words) and any(w[:1].isupper() for w in words[1:])


def phrase_variants(title):
    """A title with a lowercase word ("Chiến tranh Việt Nam") also counts in running text as "chiến tranh Việt Nam"."""
    return {title, title[:1].lower() + title[1:]}


def word_ngrams(body, lengths):
    words = [w.strip("()[]\"'“”‘’,;:.!?…") for w in body.split()]
    return {" ".join(words[i : i + n]) for n in lengths for i in range(len(words) - n + 1)}


def read_database(path):
    """Candidate subjects from first sentences, and how many other articles mention each name.

    A name of capitalised words counts only as a maximal capitalised run. A
    continuation title that names something with a lowercase word in it
    (``named_phrase``) cannot be found that way, so its exact phrase is matched.
    """
    pools, groups = defaultdict(list), defaultdict(list)
    with closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)) as db:
        intros = db.execute(
            "SELECT p.article_id, p.title, p.url, p.body FROM articles a JOIN passages p "
            "ON p.rowid = a.first_passage"
        ).fetchall()
        for article_id, title, url, body in intros:
            sentence = first_sentence(body)
            source = {"article_id": article_id, "title": title, "url": url, "sentence": sentence[:600]}
            m = PERSON.search(sentence)
            # A person's opening carries life dates in parentheses.
            if m and m.group("subj") == title and re.search(r"\b\d{3,4}\b", m.group("paren") or ""):
                pools["person"].append(
                    {**source, "occ": m.group("occ"), "nat": m.group("nat"), "born": birth_year(m.group("paren"))}
                )
                groups["person"].append({**source, "kind": occupation_class(m.group("occ")) or "khác"})
                continue
            m = CAPITAL.search(sentence)
            if m and m.group("subj") == title:
                pools["capital"].append({**source, "country": m.group("obj")})
            m = COUNTRY.search(sentence)
            if m and m.group("subj") == title:
                pools["country"].append({**source, "region": m.group("region")})
            m = CITY.search(sentence)
            if m and m.group("subj") == title:
                pools["city"].append({**source, "country": m.group("obj")})
            if sentence.startswith(title) and " " in title:  # one-syllable titles are ambiguous words
                head = without_parentheses(sentence).split(" là ", 1)
                definition = (" là " + head[1]) if len(head) == 2 else ""
                for name, pattern in GROUPS.items():
                    match = pattern.search(definition[:80])
                    if match:
                        kind = KIND_ALIAS.get(match.group("kind"), match.group("kind"))
                        groups[name].append({**source, "kind": kind})
                        break
        names = {item["title"] for pool in (*pools.values(), *groups.values()) for item in pool}
        names |= {item["nat"] for item in pools["person"]}
        names |= {item["country"] for item in pools["capital"] + pools["city"]}
        owner = {item["title"]: item["article_id"] for pool in (*pools.values(), *groups.values()) for item in pool}
        phrases = {
            variant: item["title"]
            for group in groups.values()
            for item in group
            if named_phrase(item["title"])
            for variant in phrase_variants(item["title"])
        }
        lengths = sorted({len(variant.split()) for variant in phrases})
        mentions = defaultdict(set)
        year_freq, occ_freq = Counter(), Counter()
        for article_id, body in db.execute("SELECT article_id, body FROM passages"):
            found = set(capitalized_runs(body)) & names
            found |= {phrases[p] for p in word_ngrams(body, lengths) & phrases.keys()}
            for name in found:
                if owner.get(name) != article_id:
                    mentions[name].add(article_id)
            year_freq.update(set(YEAR.findall(body)))
            occ_freq.update(OCCUPATION_AFTER_LA.findall(body))
    popularity = {name: len(articles) for name, articles in mentions.items()}
    frequency = {
        "name": lambda c: popularity.get(c.strip(), 0),
        "year": lambda c: year_freq[c.strip()],
        "occupation": lambda c: occ_freq[c.strip()],
    }
    return pools, groups, popularity, frequency


def compatible(a, b):
    """Two items may share a block when each gold answer is plainly wrong for the other subject."""
    x, y = a["gold"], b["gold"]
    if overlapping(x, y) or x.startswith(y) or y.startswith(x):
        return False
    if x.strip() in b["source"]["sentence"] or y.strip() in a["source"]["sentence"]:
        return False
    if a["relation"] == "birth_year":
        return int(x) // 100 == int(y) // 100 and abs(int(x) - int(y)) >= 5
    return True


def blocks_of(rows, size, wanted):
    """Greedy blocks of ``size`` items with pairwise compatible gold answers, in priority order."""
    open_blocks, done = [], []
    for row in rows:
        for block in open_blocks:
            if all(compatible(row, other) for other in block):
                block.append(row)
                if len(block) == size:
                    open_blocks.remove(block)
                    done.append(block)
                break
        else:
            open_blocks.append([row])
        if len(done) == wanted // size:
            break
    return done


def assign_split(rows, key, unit, dev_share, *, stratum=lambda row: 0, forced=frozenset()):
    """Dev or test for whole units (blocks, prompts), separately for each value of ``key``.

    Units in ``forced`` go to dev and count against their own stratum. The
    remaining dev places go to the strata still short of ``dev_share`` of their
    units, by largest remainder; within a stratum every k-th unit in SHA-256
    order goes to dev.
    """
    share = Fraction(dev_share).limit_denominator(1000)
    for name in sorted({r[key] for r in rows}):
        members = [r for r in rows if r[key] == name]
        strata = defaultdict(list)
        for u in sorted({unit(r): stratum(r) for r in members}.items(), key=lambda p: h(SPLIT_SALT, p[0])):
            strata[u[1]].append(u[0])
        units = sum(len(us) for us in strata.values())
        dev = {u for us in strata.values() for u in us if u in forced}
        places = max(0, round(units * share) - len(dev))
        short = {s: max(Fraction(0), len(us) * share - sum(u in forced for u in us)) for s, us in strata.items()}
        total = sum(short.values())
        exact = {s: places * short[s] / total if total else Fraction(0) for s in strata}
        given = {s: int(exact[s]) for s in strata}
        for s in sorted(strata, key=lambda s: (-(exact[s] - given[s]), str(s)))[: places - sum(given.values())]:
            given[s] += 1
        for s, us in strata.items():
            rest = [u for u in us if u not in forced]
            need = min(len(rest), given[s])
            dev |= {u for i, u in enumerate(rest) if (i + 1) * need // len(rest) > i * need // len(rest)}
        for row in members:
            row["split"] = "dev" if unit(row) in dev else "test"


def build(
    pools,
    groups,
    popularity,
    frequency,
    excluded,
    *,
    per_relation,
    per_group,
    dev_only=frozenset(),
    min_prompt_popularity=MIN_PROMPT_POPULARITY,
):
    def ranked(items):
        return sorted(
            (i for i in items if i["title"] not in excluded),
            key=lambda i: (-popularity.get(i["title"], 0), h(i["title"])),
        )

    used, items, prompts = set(), [], []

    def emit(relation, blocks):
        for number, block in enumerate(blocks):
            golds = [row["gold"] for row in block]
            for row in block:
                source = row["source"]
                candidates = golds[:]
                random.Random(int(h("order", relation, source["title"]), 16)).shuffle(candidates)
                kind = FREQUENCY_KIND[relation]
                items.append(
                    {
                        "id": f"{relation}-{h(relation, source['title'])[:10]}",
                        "relation": relation,
                        "block": f"{relation}-{number:02d}",
                        "split": None,
                        "subject": source["title"],
                        "prompt": row["prompt"],
                        "prior_prompt": PRIOR[relation].format(occ=row.get("occ", "")),
                        "candidates": candidates,
                        "answer_index": candidates.index(row["gold"]),
                        "answer": row["gold"],
                        "popularity": popularity.get(source["title"], 0),
                        "candidate_frequency": [frequency[kind](c) for c in candidates] if kind else None,
                        "source": {k: source[k] for k in SOURCE_FIELDS},
                    }
                )
                used.add(source["title"])

    # Continuation prompts take the most mentioned subjects first, round-robin over
    # kinds; up to half of each group mentions Việt Nam (outside parentheses).
    for group in PROMPT_GROUPS:
        ordered = [
            g
            for g in ranked(groups[group])
            if popularity.get(g["title"], 0) >= min_prompt_popularity
            and not (group != "city" and ADMINISTRATIVE.search(without_parentheses(g["sentence"])))
        ]
        about_vietnam = [bool(VIETNAM.search(without_parentheses(g["sentence"]))) for g in ordered]
        local = diverse([g for g, flag in zip(ordered, about_vietnam) if flag], per_group // 2)
        other = diverse([g for g, flag in zip(ordered, about_vietnam) if not flag], per_group - len(local))
        for source in local + other:
            used.add(source["title"])
            prompts.append(
                {
                    "id": f"{group}-{h(group, source['title'])[:10]}",
                    "group": group,
                    "split": None,
                    "kind": source["kind"],
                    "vietnam_related": source in local,
                    "prompt": f"{source['title']} là",
                    "popularity": popularity.get(source["title"], 0),
                    "source": {k: source[k] for k in SOURCE_FIELDS},
                }
            )

    nat_counts = Counter(item["nat"] for item in pools["person"])
    frequent = {n for n, k in nat_counts.items() if k >= 8}
    # Drop one-word values that begin a longer value ("Hoa" / "Hoa Kỳ"): usually a cut-off name.
    nationality_pool = sorted(
        n
        for n in frequent
        if n not in TRUNCATED and not (" " not in n and any(o.startswith(n + " ") for o in frequent))
    )
    countries = ({item["title"] for item in pools["country"]} | set(nationality_pool)) - TRUNCATED

    # People go round-robin to the three person relations in popularity order, so no relation gets only the famous.
    people = [p for p in ranked(pools["person"]) if p["nat"] in nationality_pool and p["title"] not in used]
    order = ["nationality", "occupation", "birth_year"]
    person_rows = {r: [] for r in order}
    for index, person in enumerate(people):
        occ = occupation_class(person["occ"])
        for relation in order[index % 3 :] + order[: index % 3]:
            if relation == "occupation" and not occ or relation == "birth_year" and not person["born"]:
                continue
            gold, prompt = {
                "nationality": (f" {person['nat']}", f"{person['title']} là một {person['occ']} người"),
                "occupation": (f" {occ}", f"{person['title']} là một"),
                "birth_year": (f" {person['born']}", f"{person['title']} sinh năm"),
            }[relation]
            person_rows[relation].append(
                {"relation": relation, "gold": gold, "prompt": prompt, "occ": person["occ"], "source": person}
            )
            break
    for relation in order:
        emit(relation, blocks_of(person_rows[relation], 5, per_relation))

    capital_rows = [
        {"relation": "capital", "gold": f" {c['country']}", "prompt": f"{c['title']} là thủ đô của", "source": c}
        for c in ranked(pools["capital"])
        if c["country"] in countries and c["title"] not in used
    ]
    emit("capital", blocks_of(capital_rows, 5, per_relation))

    # Four continents: the database holds too few Oceania countries for blocks of five.
    continent_rows = []
    for country in ranked(pools["country"]):
        gold = continent(country["region"])
        mentioned = {c for c in CONTINENTS if c.strip() in country["sentence"]}
        if (
            gold in (None, " châu Đại Dương")
            or country["title"] in TRANSCONTINENTAL
            or mentioned - {gold}
            or country["title"] in used
        ):
            continue
        continent_rows.append(
            {
                "relation": "continent",
                "gold": gold,
                "prompt": f"{country['title']} là một quốc gia ở",
                "source": country,
            }
        )
    emit("continent", blocks_of(continent_rows, 4, per_relation))

    # Capitals are measured by the capital relation only.
    capital_titles = {c["title"] for c in pools["capital"]}
    city_rows = [
        {
            "relation": "city_country",
            "gold": f" {c['country']}",
            "prompt": f"{c['title']} là một thành phố của",
            "source": c,
        }
        for c in ranked(pools["city"])
        if c["country"] in countries
        and c["title"] not in used
        and c["title"] not in capital_titles
        and "thủ đô" not in without_parentheses(c["sentence"])
    ]
    emit("city_country", blocks_of(city_rows, 5, per_relation))

    # Subjects whose results were looked at while the set was designed stay out of test.
    assign_split(
        items, "relation", lambda r: r["block"], 0.4, forced={i["block"] for i in items if i["subject"] in dev_only}
    )
    assign_split(
        prompts,
        "group",
        lambda r: r["source"]["title"],
        0.5,
        stratum=lambda r: not r["vietnam_related"],
        forced=set(dev_only),
    )
    return items, prompts, nationality_pool


def add_exposure(items, train_path):
    """Training articles (v3) holding the subject; the subject and answer; the source sentence."""
    exposure = {i["id"]: {"subject_articles": 0, "subject_and_answer_articles": 0, "source_sentence": 0} for i in items}
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            text = unicodedata.normalize("NFC", json.loads(line)["text"])
            for i in items:
                if i["subject"] in text:
                    e = exposure[i["id"]]
                    e["subject_articles"] += 1
                    e["subject_and_answer_articles"] += i["answer"].strip() in text
                    e["source_sentence"] += i["source"]["sentence"] in text
    for i in items:
        i["v3_train_exposure"] = exposure[i["id"]]


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--train", type=Path, default=TRAIN)
    parser.add_argument(
        "--exclude",
        type=Path,
        help="review file: {\"subjects\": {title: reason}} left out, "
        "{\"dev_only\": {title: reason}} kept out of test",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-relation", type=int, default=50)
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument(
        "--min-prompt-popularity",
        type=int,
        default=MIN_PROMPT_POPULARITY,
        help="fewest articles that must mention a prompt subject (default %(default)s)",
    )
    parser.add_argument(
        "--all-test",
        action="store_true",
        help="put every item and prompt in test: a further test set, with dev kept from an earlier set",
    )
    args = parser.parse_args()
    review = json.loads(args.exclude.read_text(encoding="utf-8")) if args.exclude else {}
    excluded, dev_only = review.get("subjects", {}), review.get("dev_only", {})
    if any((args.out / name).exists() for name in ("cloze.jsonl", "prompts.jsonl", "summary.json")):
        raise SystemExit(f"Refusing to overwrite the set in {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    pools, groups, popularity, frequency = read_database(args.database)
    items, prompts, nationality_pool = build(
        pools,
        groups,
        popularity,
        frequency,
        excluded,
        per_relation=args.per_relation,
        per_group=args.per_group,
        dev_only=set(dev_only),
        min_prompt_popularity=args.min_prompt_popularity,
    )
    if args.all_test:
        if dev_only:
            raise SystemExit("--all-test has no dev split: list subjects seen while building under \"subjects\"")
        for row in (*items, *prompts):
            row["split"] = "test"
    add_exposure(items, args.train)
    write_jsonl(args.out / "cloze.jsonl", items)
    write_jsonl(args.out / "prompts.jsonl", prompts)
    known = {item["title"] for pool in (*pools.values(), *groups.values()) for item in pool}
    summary = {
        "pools": {k: len(v) for k, v in pools.items()},
        "groups": {k: len(v) for k, v in groups.items()},
        "nationality_pool": nationality_pool,
        "items": Counter(i["relation"] for i in items),
        "items_by_split": Counter(f"{i['relation']}/{i['split']}" for i in items),
        "prompts": Counter(p["group"] for p in prompts),
        "vietnam_related_prompts": Counter(p["group"] for p in prompts if p["vietnam_related"]),
        "excluded": len(excluded),
        "exclusions_matching_no_candidate": sorted(set(excluded) - known),
        **({"all_test": True} if args.all_test else {}),
        **(
            {"min_prompt_popularity": args.min_prompt_popularity}
            if args.min_prompt_popularity != MIN_PROMPT_POPULARITY
            else {}
        ),
        "inputs_sha256": {
            shown(path): sha256(path)
            for path in (args.database, args.train, Path(__file__), *([args.exclude] if args.exclude else []))
        },
        "outputs_sha256": {name: sha256(args.out / name) for name in ("cloze.jsonl", "prompts.jsonl")},
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("items", "prompts", "vietnam_related_prompts", "excluded", "exclusions_matching_no_candidate")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

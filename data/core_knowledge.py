"""Core knowledge text built by rule from a train split, in three training arms.

The leads of the most mentioned train articles are restated in several ways and
packed into extra training documents, so the facts a reader is most likely to
ask about are seen many times and in different words. Everything comes from the
train split itself, after every paragraph holding a source sentence of the
listed evaluation sets has been removed (``data.eval_decontam``); no other text
and no other model is used.

Restatements of one lead (``variants``):

* ``original``: the lead, at most four sentences and 700 characters;
* ``definition``: "<name> là <predicate>." from the first sentence, brackets
  removed and the predicate cut at its first comma or semicolon after six words;
* ``brackets``: the dates and other-language names of the first bracket as
  sentences of their own ("<name> sinh năm 1913 và mất năm 1995.");
* ``full_name``: the lead with a sentence-initial "Ông", "Bà" or "Nó" replaced
  by the name, only when one was replaced;
* ``permuted``: the first sentence, then the others in a new order each round;
* ``mention``: up to ``--mentions`` sentences of other train articles naming
  the subject, chosen by hash.

Arms, each a manifest sharing the val and test files of the base version:

* ``G``: the cleaned general split only;
* ``R``: general plus the original leads, repeated round after round;
* ``A``: general plus all restatements, repeated round after round.

Core paragraphs of R and A start with the same tag, so A - R isolates the
restating. A fills its core budget, ``share`` of all train targets; R stops at
the first document that reaches the core targets of A. Core paragraphs are
shuffled within a round and packed into documents of at most 8,000 characters.

  python -m data.core_knowledge --base outputs/v4-wiki-r3/manifest-256.json \\
      --eval configs/wiki-eval-v1 configs/wiki-eval-v2-test configs/wiki-eval-v3-test \\
      configs/wiki-eval-v4-test --popularity runs/popularity-train-r2.jsonl \\
      --output outputs/v4-wiki-r4-core --workers 24
"""

import argparse
from collections import Counter
import hashlib
import heapq
import json
from multiprocessing import get_context
from pathlib import Path
import random
import re
import shutil
import sys

from data.eval_decontam import EVAL_FILES, Matcher, clean_article, load_eval
from data.vi_tokenizer import encode_document, load_text_tokenizer
from data.wiki_v4_scan import base_title, mentions, name_tables

FIELDS = ("id", "url", "title", "text")
TAG = "Mục từ:"
LEAD_SENTENCES = 4
LEAD_CHARS = 700
DOCUMENT_CHARS = 8000
MENTION_CHARS = (40, 250)
HEADING_CHARS = 40
DEFINITION_MIN_WORDS = 6
DEFINITION_MAX_WORDS = 35
PRONOUNS = ("Ông", "Bà", "Nó")
MENTION_OPENERS = re.compile(r"^(Ông|Bà|Anh|Cô|Chị|Nó|Họ|Hắn|Đây|Đó|Điều này|Cùng|Ngoài ra|Tuy nhiên)\b")
_BREAK = re.compile(r"(?<=[.!?…])\s+")
_BRACKET = re.compile(r"\s*\([^()]*\)")
_YEAR = re.compile(r"\d{3,4}")
_SPAN = re.compile(r"^(?:sinh\s+)?(?P<birth>[^–\-;]*?)\s*[–\-]\s*(?:mất\s+)?(?P<death>[^–\-;]*)$")
_STATE = {}


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(*parts):
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()


def _init(state):
    _STATE.clear()
    _STATE.update(state)
    if "tokenizer_path" in state:
        _STATE["tokenizer"] = load_text_tokenizer(state["tokenizer_path"], expected_sha256=state["tokenizer_sha256"])


def mapped(function, items, workers, state):
    """``function`` over ``items`` in order, in forked worker processes when ``workers`` > 1."""
    if workers <= 1:
        _init(state)
        yield from map(function, items)
        return
    with get_context("fork").Pool(workers, initializer=_init, initargs=(state,)) as pool:
        yield from pool.imap(function, items, chunksize=64)


# --- Restating one lead -------------------------------------------------------------------------


def sentences(paragraph):
    """Sentences of a paragraph; no break after an initial ("J.") or a dotted abbreviation ("D.O.A.")."""
    out = []
    for part in _BREAK.split(paragraph.strip()):
        if out and not _opens_sentence(part, out[-1]):
            out[-1] += " " + part
        elif part:
            out.append(part)
    return out


def _opens_sentence(part, previous):
    head = part.lstrip("\"“‘(")[:1]
    if not (head.isupper() or head.isdigit()):
        return False
    last = previous.rsplit(None, 1)[-1].rstrip(".!?…")
    return not (len(last) == 1 and last.isupper()) and "." not in last


def is_heading(line):
    return len(line) < HEADING_CHARS and not line.rstrip().endswith((".", "!", "?", ":", "…"))


def lead_sentences(text):
    """Sentences of the lead (the paragraphs before the first heading), at most four and 700 characters."""
    body = []
    for line in (x.strip() for x in text.split("\n")):
        if not line:
            continue
        if is_heading(line):
            if body:
                break
            continue
        body.extend(sentences(line))
        if len(body) >= LEAD_SENTENCES:
            break
    kept, size = [], 0
    for sentence in body[:LEAD_SENTENCES]:
        if sentence.endswith(":") or (kept and size + len(sentence) + 1 > LEAD_CHARS):
            break
        kept.append(sentence)
        size += len(sentence) + 1
    return kept


def without_brackets(text):
    previous = None
    while previous != text:
        previous, text = text, _BRACKET.sub("", text)
    return re.sub(r"\s+([,.;:])", r"\1", text).strip()


def definition(name, first):
    """ "<name> là <predicate>." from the first sentence, or None without a short subject before "là"."""
    plain = without_brackets(first)
    head, sep, predicate = plain.partition(" là ")
    if not sep or len(head.split()) > 12:
        return None
    words = name.casefold().split()
    if sum(w in head.casefold().split() for w in words) * 2 <= len(words):
        return None
    predicate = predicate.strip().rstrip(".!?… ")
    for cut in re.finditer(r"[,;]\s| – ", predicate):
        if len(predicate[: cut.start()].split()) >= DEFINITION_MIN_WORDS:
            predicate = predicate[: cut.start()]
            break
    if not 2 <= len(predicate.split()) <= DEFINITION_MAX_WORDS:
        return None
    return f"{name} là {predicate}."


def _date(text):
    text = text.strip(" ,;")
    if not _YEAR.search(text) or "?" in text:
        return None
    if re.match(r"^(ngày|năm|tháng|khoảng|vào)\b", text):
        return text
    return f"ngày {text}" if "tháng" in text else f"năm {text}"


def bracket_sentences(name, first):
    """Dates and other-language names of the first bracket before "là", as sentences of their own."""
    match = re.search(r"\(([^()]*)\)", first)
    if not match or " là " not in first[match.end() :]:
        return []
    out = []
    for part in (p.strip() for p in match.group(1).split(";")):
        label, colon, value = (x.strip() for x in part.partition(":"))
        if colon and value and re.match(r"^(tiếng|chữ|tên)\b", label) and len(label.split()) <= 3:
            phrase = label[:1].upper() + label[1:] if label.startswith("tên") else f"Tên {label}"
            out.append(f"{phrase} của {name} là {value}.")
            continue
        span = _SPAN.match(part)
        if span and _YEAR.search(span.group("death")):
            birth, death = _date(span.group("birth")), _date(span.group("death"))
            if birth and death:
                out.append(f"{name} sinh {birth} và mất {death}.")
            elif death:
                out.append(f"{name} mất {death}.")
            continue
        if part.startswith("sinh") and (birth := _date(part[4:])):
            out.append(f"{name} sinh {birth}.")
    return out


def full_name(name, lead):
    """The lead with a sentence-initial pronoun replaced by the name; None when none was."""
    changed, out = False, [lead[0]]
    for sentence in lead[1:]:
        word, _, rest = sentence.partition(" ")
        if word in PRONOUNS and rest[:1].islower():
            sentence, changed = f"{name} {rest}", True
        out.append(sentence)
    return " ".join(out) if changed else None


def variants(title, text):
    """Fixed restatements of a lead: {kind: text}; ``permuted`` is made per round from ``lead``."""
    lead = lead_sentences(text)
    if not lead:
        return {}
    name = base_title(title)
    out = {"original": " ".join(lead)}
    if short := definition(name, lead[0]):
        out["definition"] = short
    if moved := bracket_sentences(name, lead[0]):
        out["brackets"] = " ".join(moved)
    if replaced := full_name(name, lead):
        out["full_name"] = replaced
    return out


def permuted(title, lead, rng):
    """The first sentence, then the others (pronouns replaced) in a new order; None below three sentences."""
    if len(lead) < 3:
        return None
    rest = sentences(full_name(base_title(title), lead) or " ".join(lead))[1:]
    rng.shuffle(rest)
    return " ".join([lead[0], *rest])


# --- Corpus passes --------------------------------------------------------------------------------


def _clean(line):
    article = json.loads(line)
    cleaned, record = clean_article(article, _STATE["matcher"], {}, False)
    return (None if cleaned is None else {k: cleaned[k] for k in FIELDS}), record


def _mention_sentences(row):
    """{subject id: [(hash, sentence)]} for the sentences of one article that name a core subject."""
    found = {}
    low, high = MENTION_CHARS
    for line in row["text"].split("\n"):
        for sentence in sentences(line):
            if not low <= len(sentence) <= high or not sentence[:1].isupper() or not sentence.endswith((".", "!", "?")):
                continue
            if MENTION_OPENERS.match(sentence):
                continue
            for subject in mentions(sentence, _STATE["runs"], _STATE["phrases"], _STATE["lengths"]):
                if subject != str(row["id"]):
                    found.setdefault(subject, []).append((digest(subject, row["id"], sentence), sentence))
    return found


def _count(text):
    return len(encode_document(_STATE["tokenizer"], text, _STATE["special"])) - 1


def choose_core(rows, popularity, count):
    """Ids of the ``count`` most popular train articles with a lead; ambiguous or unmentioned titles skipped."""
    missing = [r["id"] for r in rows if r["id"] not in popularity]
    if missing:
        raise ValueError(f"{len(missing)} train articles have no popularity score")
    ranked = sorted(
        (
            r
            for r in rows
            if not popularity[r["id"]]["ambiguous"]
            and popularity[r["id"]]["popularity"] > 0
            and lead_sentences(r["text"])
        ),
        key=lambda r: (-popularity[r["id"]]["popularity"], digest(r["id"])),
    )
    return [r["id"] for r in ranked[:count]]


def pack(paragraphs, limit=DOCUMENT_CHARS):
    """Consecutive groups of paragraphs whose newline-joined text stays within ``limit`` (a longer one alone)."""
    groups, current, size = [], [], 0
    for paragraph in paragraphs:
        if current and size + 1 + len(paragraph) > limit:
            groups.append(current)
            current, size = [], 0
        size += len(paragraph) + (1 if current else 0)
        current.append(paragraph)
    if current:
        groups.append(current)
    return groups


def round_paragraphs(arm, subjects, round_number, seed):
    """(subject id, kind, tagged paragraph) of one round of ``arm``, in a shuffled order."""
    rng = random.Random(digest(seed, arm, round_number))
    out = []
    for subject in subjects:
        if arm == "R":
            out.append((subject["id"], "original", subject["variants"]["original"]))
            continue
        out += [(subject["id"], kind, text) for kind, text in subject["variants"].items()]
        if text := permuted(subject["title"], subject["lead"], rng):
            out.append((subject["id"], "permuted", text))
        out += [(subject["id"], "mention", text) for text in subject["mentions"]]
    rng.shuffle(out)
    return [(subject, kind, f"{TAG} {text}") for subject, kind, text in out]


def core_documents(arm, subjects, seed, budget, workers, state):
    """Packed core documents of ``arm`` until their targets reach ``budget``; with exposure counts."""
    documents, targets, exposures = [], 0, Counter()
    round_number = 0
    while targets < budget:
        tagged = round_paragraphs(arm, subjects, round_number, seed)
        if not tagged:
            raise ValueError("No core paragraphs")
        groups = pack([t for _, _, t in tagged])
        owners, cursor = [], 0
        for group in groups:
            owners.append(tagged[cursor : cursor + len(group)])
            cursor += len(group)
        texts = ["\n".join(group) for group in groups]
        for text, owned, count in zip(texts, owners, list(mapped(_count, texts, workers, state))):
            if targets >= budget:
                break
            documents.append(
                {"id": f"core-{arm}-{round_number}-{len(documents)}", "url": "", "title": "", "text": text}
            )
            targets += count
            exposures.update((subject, kind) for subject, kind, _ in owned)
        round_number += 1
    return documents, targets, exposures, round_number


# --- Build ----------------------------------------------------------------------------------------


def kind_counts(exposures):
    out = Counter()
    for (_, kind), value in exposures.items():
        out[kind] += value
    return dict(out)


def read_popularity(path):
    out = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                out[str(row["id"])] = row
    return out


def write_jsonl(path, rows):
    with open(path, "x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(
    base_path,
    output,
    *,
    eval_dirs,
    popularity_path,
    root=Path("."),
    core_count=30000,
    mention_count=4,
    share=0.5,
    seed=35,
    workers=1,
):
    root, output = Path(root), Path(output)
    if (root / output).exists():
        raise FileExistsError(f"Refusing to overwrite {root / output}")
    if not 0 < share < 1:
        raise ValueError("share must be within (0, 1)")
    if not eval_dirs:
        raise ValueError("At least one evaluation set is required")
    base = json.loads((root / base_path).read_text(encoding="utf-8"))
    files, token_config = base["split"]["files"], base["tokenizer"]
    for name, record in files.items():
        if file_hash(root / record["file"]) != record["sha256"]:
            raise ValueError(f"Split {name} does not match the base manifest")

    sentences_by_text, eval_hashes = {}, {}
    for directory in eval_dirs:
        found, _ = load_eval(directory)
        for sentence, ids in found.items():
            sentences_by_text.setdefault(sentence, []).extend(f"{Path(directory).name}/{i}" for i in ids)
        eval_hashes[str(directory)] = {name: file_hash(Path(directory) / name) for name in EVAL_FILES}
    rows, records = [], []
    with open(root / files["train"]["file"], encoding="utf-8") as stream:
        lines = (line for line in stream if line.strip())
        for cleaned, record in mapped(_clean, lines, workers, {"matcher": Matcher(sentences_by_text)}):
            if record is not None:
                records.append(record)
            if cleaned is not None:
                rows.append(cleaned)

    popularity = read_popularity(popularity_path)
    by_id = {r["id"]: r for r in rows}
    core_ids = choose_core(rows, popularity, core_count)
    candidates = [(i, by_id[i]["title"]) for i in core_ids]
    runs, phrases, ambiguous = name_tables(candidates, [r["title"] for r in rows])
    named = set(runs.values()) | set(phrases.values())
    state = {"runs": runs, "phrases": phrases, "lengths": sorted({len(p.split()) for p in phrases})}
    heaps = {}
    for found in mapped(_mention_sentences, rows, workers, state):
        for subject, entries in found.items():
            heap = heaps.setdefault(subject, [])
            for key, sentence in entries:
                item = (-int(key[:15], 16), sentence)
                if any(sentence == kept for _, kept in heap):
                    continue
                if len(heap) < mention_count:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
    subjects = []
    for rank, article_id in enumerate(core_ids, 1):
        row = by_id[article_id]
        chosen = sorted(heaps.get(article_id, []), reverse=True)
        subjects.append(
            {
                "rank": rank,
                "id": article_id,
                "title": row["title"],
                "popularity": popularity[article_id]["popularity"],
                "lead": lead_sentences(row["text"]),
                "variants": variants(row["title"], row["text"]),
                "mentions": [sentence for _, sentence in chosen],
                "named": article_id in named,
            }
        )

    (root / output).mkdir(parents=True)
    tokenizer_path = output / "tokenizer" / Path(token_config["file"]).name
    (root / tokenizer_path).parent.mkdir()
    shutil.copyfile(root / token_config["file"], root / tokenizer_path)
    if file_hash(root / tokenizer_path) != token_config["sha256"]:
        raise ValueError("Tokenizer copy differs from the base manifest")
    count_state = {
        "tokenizer_path": str(root / tokenizer_path),
        "tokenizer_sha256": token_config["sha256"],
        "special": token_config["special_token_ids"],
    }
    general_targets = sum(mapped(_count, (r["text"] for r in rows), workers, count_state))
    budget = round(general_targets * share / (1 - share))
    core_a, targets_a, exposures_a, rounds_a = core_documents("A", subjects, seed, budget, workers, count_state)
    core_r, targets_r, exposures_r, rounds_r = core_documents("R", subjects, seed, targets_a, workers, count_state)

    shared = {}
    (root / output / "shared").mkdir()
    for name, record in files.items():
        if name == "train":
            continue
        target = output / "shared" / Path(record["file"]).name
        shutil.copyfile(root / record["file"], root / target)
        if file_hash(root / target) != record["sha256"]:
            raise ValueError(f"Copy of {name} differs from the base manifest")
        shared[name] = {**record, "file": target.as_posix(), "origin": record["file"]}
    write_jsonl(
        root / output / "core.jsonl",
        (
            {k: s[k] for k in ("rank", "id", "title", "popularity", "named")}
            | {
                "kinds": sorted(s["variants"]) + (["permuted"] if len(s["lead"]) >= 3 else []),
                "mentions": len(s["mentions"]),
                "paragraphs_A": sum(v for (i, _), v in exposures_a.items() if i == s["id"]),
                "paragraphs_R": exposures_r[(s["id"], "original")],
            }
            for s in subjects
        ),
    )
    write_jsonl(
        root / output / "samples.jsonl",
        (
            {
                "rank": s["rank"],
                "title": s["title"],
                "variants": s["variants"],
                "mentions": s["mentions"],
                "permuted": permuted(s["title"], s["lead"], random.Random(digest(seed, "sample", s["id"]))),
            }
            for s in subjects[:300]
        ),
    )

    rounds = {"A": rounds_a, "R": rounds_r}
    arms = {"G": [], "R": core_r, "A": core_a}
    core_targets = {"G": 0, "R": targets_r, "A": targets_a}
    summary = {"arms": {}}
    for arm, documents in arms.items():
        directory = output / f"arm-{arm}"
        (root / directory / "splits").mkdir(parents=True)
        train_path = directory / "splits" / "train.jsonl"
        write_jsonl(root / train_path, rows + documents)
        train = {
            "file": train_path.as_posix(),
            "sha256": file_hash(root / train_path),
            "articles": len(rows) + len(documents),
            "general_articles": len(rows),
            "core_documents": len(documents),
            "text_bytes_utf8": sum(len(r["text"].encode("utf-8")) for r in rows + documents),
            "expected_targets_with_eos": general_targets + core_targets[arm],
            "general_targets": general_targets,
            "core_targets": core_targets[arm],
            "origin": files["train"]["file"],
        }
        changes = {
            "eval_decontamination": {
                "eval": eval_hashes,
                "rule": "paragraphs holding a source sentence of any listed evaluation set "
                "removed (data.eval_decontam); the rest of the article kept",
            },
            "core": (
                None
                if arm == "G"
                else {
                    "arm": arm,
                    "tag": TAG,
                    "subjects": len(subjects),
                    "rounds_started": rounds[arm],
                    "popularity": str(popularity_path),
                    "popularity_sha256": file_hash(popularity_path),
                    "lowest_popularity": subjects[-1]["popularity"] if subjects else None,
                    "mentions_per_subject": mention_count,
                    "share_target": share,
                    "seed": seed,
                    "kinds": kind_counts(exposures_a if arm == "A" else exposures_r),
                    "rule": "data.core_knowledge: top subjects by popularity, leads restated by rule (A) or "
                    "verbatim (R), tagged, shuffled per round, packed",
                }
            ),
        }
        manifest = {
            "version": f"{output.name}-{arm}-c{base['batch_contract']['context_length']}",
            "source": base["source"],
            "selection": {
                "derived_from": {"manifest": str(base_path), "sha256": file_hash(root / base_path)},
                "changes": changes,
                "base_selection": base["selection"],
            },
            "split": {
                **base["split"],
                "files": {"train": train, **shared},
                "audit": "../build.json",
                "selection": "../core.jsonl",
            },
            "tokenizer": {**token_config, "file": tokenizer_path.as_posix()},
            "batch_contract": base["batch_contract"],
        }
        manifest_path = root / directory / f"manifest-{base['batch_contract']['context_length']}.json"
        with open(manifest_path, "x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        summary["arms"][arm] = {
            "manifest": (directory / manifest_path.name).as_posix(),
            "manifest_sha256": file_hash(manifest_path),
            "train": {k: v for k, v in train.items() if k != "file"},
        }

    per_subject_a = Counter()
    for (subject, _), value in exposures_a.items():
        per_subject_a[subject] += value
    spread = sorted(per_subject_a[s["id"]] for s in subjects)
    summary |= {
        "base": {"manifest": str(base_path), "sha256": file_hash(root / base_path)},
        "decontamination": {
            "eval": eval_hashes,
            "sentences": len(sentences_by_text),
            "articles_changed": sum(r["reason"] == "eval_sentence" for r in records),
            "articles_removed": sum(r["reason"] == "eval_sentence_only" for r in records),
            "paragraphs_removed": sum(len(r.get("paragraphs", [])) for r in records),
            "eval_items_matched": len({i for r in records for p in r.get("paragraphs", []) for i in p["items"]}),
        },
        "core": {
            "subjects": len(subjects),
            "ambiguous_names": len(ambiguous),
            "named_for_mentions": sum(s["named"] for s in subjects),
            "with_definition": sum("definition" in s["variants"] for s in subjects),
            "with_brackets": sum("brackets" in s["variants"] for s in subjects),
            "with_full_name": sum("full_name" in s["variants"] for s in subjects),
            "with_permuted": sum(len(s["lead"]) >= 3 for s in subjects),
            "mentions": Counter(len(s["mentions"]) for s in subjects),
            "paragraphs_A_per_subject": (
                {"min": spread[0], "median": spread[len(spread) // 2], "max": spread[-1]} if spread else None
            ),
            "rounds": rounds,
            "budget_targets": budget,
        },
    }
    with open(root / output / "build.json", "x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({**summary, "decontamination_records": records}, ensure_ascii=False, indent=1) + "\n")
    return summary


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="Locked manifest whose train split is used")
    parser.add_argument("--eval", type=Path, nargs="+", required=True, help="Evaluation sets kept out of training")
    parser.add_argument("--popularity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--core", type=int, default=30000, help="Number of core subjects")
    parser.add_argument("--mentions", type=int, default=4, help="Mention sentences per subject")
    parser.add_argument("--share", type=float, default=0.5, help="Core share of all train targets in arm A")
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    summary = build(
        args.base,
        args.output,
        eval_dirs=args.eval,
        popularity_path=args.popularity,
        root=args.root,
        core_count=args.core,
        mention_count=args.mentions,
        share=args.share,
        seed=args.seed,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

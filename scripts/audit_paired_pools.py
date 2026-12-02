"""Independent admission audit for the two paired continuation source pools.

Compares every accepted pool article with the complete parent TRAIN file, every
evaluation split named in the parent manifest, extra held-out test files and the
frozen evaluation prompts. Reports URL/title/body identity, verbatim 13-word
overlap, rare 5-word family leads, overlap inside and between the pools, and an
independent token recount of the packed stream. Reads data only and writes one
JSON report; it never edits pools, manifests or evaluation files.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import time
import unicodedata

WORD = re.compile(r"[^\W_]+")
ARTICLE_ID = re.compile(r"-(\d{6,9})\.html")
SHORT, LONG = 5, 13
RARE_DF = 5
FAMILY_MIN_RARE = 5

_POOL5 = _POOL13 = _IDS = _TITLES = _BODIES = None


def words(text):
    return WORD.findall(unicodedata.normalize("NFC", text).lower())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def article_id(url):
    match = ARTICLE_ID.search(url or "")
    return match.group(1) if match else None


def shingles(tokens, n):
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _init(pool5, pool13, ids, titles, bodies):
    global _POOL5, _POOL13, _IDS, _TITLES, _BODIES
    _POOL5, _POOL13, _IDS, _TITLES, _BODIES = pool5, pool13, ids, titles, bodies


def _scan(task):
    """Scan the rows whose first byte lies in [start, end) of one JSONL file."""
    tag, path, start, end = task
    df = Counter()
    flagged = []
    rows = 0
    with open(path, "rb") as stream:
        if start:
            stream.seek(start - 1)
            stream.readline()
        while True:
            position = stream.tell()
            if position >= end:
                break
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            tokens = words(row.get("text", ""))
            hit5, hit13 = set(), Counter()
            for i in range(len(tokens) - SHORT + 1):
                key = " ".join(tokens[i:i + SHORT])
                j = _POOL5.get(key)
                if j is None:
                    continue
                hit5.add(j)
                if i + LONG <= len(tokens):
                    k = _POOL13.get(" ".join(tokens[i:i + LONG]))
                    if k is not None:
                        hit13[k] += 1
            df.update(hit5)
            url_id = article_id(row.get("url"))
            title = " ".join(words(row.get("title") or ""))
            body = digest(" ".join(tokens).encode())
            same_id = url_id in _IDS
            same_title = bool(title) and title in _TITLES
            same_body = body in _BODIES
            if hit13 or same_id or same_title or same_body or len(hit5) >= FAMILY_MIN_RARE:
                flagged.append(dict(file=tag, line=rows, id=row.get("id"), url=row.get("url"),
                                    title=row.get("title"), words=len(tokens), url_article_id=url_id,
                                    same_article_id=same_id, same_title=same_title, same_body=same_body,
                                    hit5=sorted(hit5), hit13=dict(hit13)))
    return tag, start, rows, df, flagged


def chunks(tag, path, parts):
    size = os.path.getsize(path)
    step = max(1, size // parts + 1)
    return [(tag, str(path), s, min(size, s + step)) for s in range(0, size, step)]


def load_pool(root, arm):
    manifest = json.loads((root / arm / "manifest.json").read_bytes())
    train = Path(manifest["split"]["files"]["train"]["file"])
    if file_sha(train) != manifest["split"]["files"]["train"]["sha256"]:
        raise ValueError(f"{arm} train.jsonl differs from its manifest")
    rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines() if line.strip()]
    return manifest, train, rows


def recount(rows, manifest, context):
    """Pack [BOS, body, EOS] per article with the tokenizer directly; count shifted targets."""
    from tokenizers import Tokenizer
    config = manifest["tokenizer"]
    if file_sha(config["file"]) != config["sha256"]:
        raise ValueError("Pool tokenizer checksum differs")
    tokenizer = Tokenizer.from_file(config["file"])
    bos, eos = config["special_token_ids"]["<bos>"], config["special_token_ids"]["<eos>"]
    stream, body_targets = [], 0
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if set(ids) & set(config["special_token_ids"].values()):
            raise ValueError("Body produced a reserved token")
        stream.extend([bos, *ids, eos])
        body_targets += len(ids) + 1
    blocks = (len(stream) - 1) // context
    targets = stream[1:blocks * context + 1]
    windows = [tuple(targets[i * context:(i + 1) * context]) for i in range(blocks)]
    return dict(articles=len(rows), document_targets_with_eos=body_targets, stream_tokens=len(stream),
                blocks=blocks, packed_targets=blocks * context,
                dropped_tail_targets=len(stream) - 1 - blocks * context,
                bos_targets=targets.count(bos), eos_targets=targets.count(eos),
                unique_target_blocks=len(set(windows)),
                stream_sha256=digest(json.dumps(stream, separators=(",", ":")).encode())), set(windows)


def prompt_records(paths):
    out = []
    spec = json.loads(Path(paths["eval"]).read_bytes())
    for part in ("development", "acceptance", "regression"):
        out += [dict(kind=part, id=p["id"], prompt=p["prompt"]) for p in spec[part]]
    fairy = json.loads(Path(paths["fairy"]).read_bytes())
    out += [dict(kind="fairytale", id=p["id"], prompt=p["prompt"]) for p in fairy["prompts"]]
    native = json.loads(Path(paths["native"]).read_bytes())
    out += [dict(kind="native", id=p["id"], prompt=p["prompt"], reference=p.get("reference", ""),
                 source_url=p.get("source_url")) for p in native["prompts"]]
    samples = json.loads(Path(paths["samples"]).read_bytes())
    out += [dict(kind="saved_sample", id=s["id"], prompt=s["prompt"], reference=s.get("text", ""))
            for s in samples]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pools", type=Path, default=Path("datasets/paired-news-20261202"))
    p.add_argument("--parent-manifest", type=Path,
                   default=Path("outputs/continuation-news-augmentation-v2/augmented-manifest.json"))
    p.add_argument("--extra-heldout", type=Path, nargs="*", default=[
        Path("outputs/continuation-news-v4b/splits/test.jsonl"),
        Path("outputs/continuation-fairytales-v1d/splits/test.jsonl")])
    p.add_argument("--eval", type=Path, default=Path("configs/continuation_eval.json"))
    p.add_argument("--fairy", type=Path, default=Path("configs/continuation_fairytale_probe.json"))
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--samples", type=Path,
                   default=Path("outputs/member-c-preparation-20261201/development-regression-samples.json"))
    p.add_argument("--articles", type=Path, nargs="*", default=[],
                   help="Extra article JSONL files (for example held-out evaluation sets) checked like pool articles")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    began = time.time()

    articles, pools, recounts, block_sets = [], {}, {}, {}
    for arm in ("narrative", "control"):
        manifest, train, rows = load_pool(a.pools, arm)
        pools[arm] = dict(manifest_sha256=file_sha(a.pools / arm / "manifest.json"),
                          train=train.as_posix(), train_sha256=manifest["split"]["files"]["train"]["sha256"],
                          rows=len(rows))
        recounts[arm], block_sets[arm] = recount(rows, manifest, manifest["batch_contract"]["context_length"])
        for row in rows:
            articles.append(dict(arm=arm, id=row["id"], article_id=row["article_id"], url=row["url"],
                                 title=row["title"], published=row["published"], section=row["section"],
                                 tokens=words(row["text"])))
    for path in a.articles:
        pools["articles:" + path.stem] = dict(file=path.as_posix(), sha256=file_sha(path))
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            articles.append(dict(arm="articles:" + path.stem, id=row["id"], article_id=article_id(row["url"]),
                                 url=row["url"], title=row["title"], published=row["published"],
                                 section=row["section"], tokens=words(row["text"])))
    if len({x["article_id"] for x in articles}) != len(articles):
        raise ValueError("An article appears twice across the checked sets")

    pool5, owners5, pool13, owners13 = {}, [], {}, []
    for index, art in enumerate(articles):
        for n, table, owners in ((SHORT, pool5, owners5), (LONG, pool13, owners13)):
            for key in set(shingles(art["tokens"], n)):
                j = table.setdefault(key, len(owners))
                if j == len(owners):
                    owners.append(set())
                owners[j].add(index)
    ids = {x["article_id"] for x in articles}
    titles = {" ".join(words(x["title"])) for x in articles}
    bodies = {digest(" ".join(x["tokens"]).encode()): i for i, x in enumerate(articles)}

    parent = json.loads(a.parent_manifest.read_bytes())
    references, tasks = {}, []
    for name, record in parent["split"]["files"].items():
        path = Path(record["file"])
        sha = file_sha(path)
        references[name] = dict(file=record["file"], sha256=sha, locked_sha256=record["sha256"],
                                sha_matches=sha == record["sha256"], locked_rows=record["articles"])
        if sha != record["sha256"]:
            raise ValueError(f"Reference {name} differs from parent manifest")
        tasks += chunks(name, path, a.workers * 2 if name == "train" else 1)
    for path in a.extra_heldout:
        name = "extra:" + path.as_posix()
        references[name] = dict(file=path.as_posix(), sha256=file_sha(path), locked_sha256=None)
        tasks += chunks(name, path, 1)

    df, flagged, scanned = Counter(), [], Counter()
    with mp.Pool(a.workers, initializer=_init, initargs=(pool5, pool13, ids, titles, set(bodies))) as workers:
        for tag, start, rows, part_df, part_flagged in workers.imap_unordered(_scan, tasks):
            df.update(part_df)
            scanned[tag] += rows
            for item in part_flagged:
                item["chunk_start"] = start
            flagged += part_flagged
    for name, info in references.items():
        info["rows_scanned"] = scanned[name]
        if info.get("locked_rows") is not None and scanned[name] != info["locked_rows"]:
            raise ValueError(f"Row count differs for {name}: {scanned[name]} != {info['locked_rows']}")

    rare_total = Counter()
    for j, owner in enumerate(owners5):
        if df[j] <= RARE_DF:
            for i in owner:
                rare_total[i] += 1
    identity, verbatim, family = [], [], []
    for item in flagged:
        per_rare, per_any = Counter(), Counter()
        for j in item["hit5"]:
            for i in owners5[j]:
                per_any[i] += 1
                if df[j] <= RARE_DF:
                    per_rare[i] += 1
        per13 = Counter()
        for j, count in item["hit13"].items():
            for i in owners13[j]:
                per13[i] += count
        base = {k: item[k] for k in ("file", "line", "id", "url", "title", "words", "url_article_id")}
        if item["same_article_id"] or item["same_title"] or item["same_body"]:
            matched = [i for i, x in enumerate(articles)
                       if x["article_id"] == item["url_article_id"]
                       or " ".join(words(x["title"])) == " ".join(words(item["title"] or ""))]
            identity.append(dict(base, same_article_id=item["same_article_id"], same_title=item["same_title"],
                                 same_body=item["same_body"],
                                 pool_articles=[articles[i]["id"] for i in matched]))
        for i, count in per13.items():
            verbatim.append(dict(base, pool_article=articles[i]["id"], arm=articles[i]["arm"],
                                 shared_13gram_positions=count,
                                 article_13grams=max(1, len(articles[i]["tokens"]) - LONG + 1)))
        for i, count in per_rare.items():
            if count >= FAMILY_MIN_RARE:
                family.append(dict(base, pool_article=articles[i]["id"], arm=articles[i]["arm"],
                                   pool_title=articles[i]["title"], shared_rare_5grams=count,
                                   article_rare_5grams=rare_total[i], shared_any_5grams=per_any[i],
                                   rare_fraction=round(count / max(1, rare_total[i]), 4)))
    family.sort(key=lambda x: -x["rare_fraction"])

    # Prompts and saved completions against the pools (no text exported).
    prompts = prompt_records(dict(eval=a.eval, fairy=a.fairy, native=a.native, samples=a.samples))
    article_text = [" " + " ".join(x["tokens"]) + " " for x in articles]
    prompt_hits = []
    for item in prompts:
        tokens = words(item["prompt"])
        full = " " + " ".join(tokens) + " "
        contains = [articles[i]["id"] for i, body in enumerate(article_text) if tokens and full in body]
        grams = set(shingles(tokens, 8))
        ref = words(item.get("reference", ""))
        grams_ref = set(shingles(ref, LONG))
        gram_hits = sorted({articles[i]["id"] for g in grams
                            for i, body in enumerate(article_text) if " " + g + " " in body})
        ref_hits = sorted({articles[i]["id"] for g in grams_ref if g in pool13 for i in owners13[pool13[g]]})
        url_hit = article_id(item.get("source_url")) in ids
        if contains or gram_hits or ref_hits or url_hit:
            prompt_hits.append(dict(kind=item["kind"], id=item["id"], prompt_words=len(tokens),
                                    prompt_sha256=digest(item["prompt"].encode()),
                                    full_prompt_in=contains, prompt_8gram_in=gram_hits,
                                    reference_13gram_in=ref_hits, source_url_same_article=url_hit))

    # Overlap inside and between the pools.
    internal = []
    for i in range(len(articles)):
        a13 = set(shingles(articles[i]["tokens"], LONG))
        for k in range(i + 1, len(articles)):
            shared = a13 & set(shingles(articles[k]["tokens"], LONG))
            if shared:
                internal.append(dict(left=articles[i]["id"], right=articles[k]["id"],
                                     same_arm=articles[i]["arm"] == articles[k]["arm"],
                                     shared_13grams=len(shared)))
    report = dict(
        schema="paired-pool-independent-audit-v1",
        tool_sha256=file_sha(Path(__file__)),
        pools=pools, recount=recounts,
        cross_arm_shared_target_blocks=len(block_sets["narrative"] & block_sets["control"]),
        references=references,
        normalization="NFC, lowercase, maximal letter/digit runs as words",
        thresholds=dict(verbatim_words=LONG, family_words=SHORT, rare_document_frequency_max=RARE_DF,
                        family_min_shared_rare=FAMILY_MIN_RARE),
        identity_matches=identity, verbatim_13gram_matches=verbatim, family_leads=family,
        prompts_checked=Counter(x["kind"] for x in prompts), prompt_hits=prompt_hits,
        pool_internal_13gram_pairs=internal,
        articles=[{k: x[k] for k in ("arm", "id", "title", "published", "section")}
                  | dict(words=len(x["tokens"]), rare_5grams=rare_total[i]) for i, x in enumerate(articles)],
        seconds=round(time.time() - began, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(rows=dict(scanned), identity=len(identity), verbatim=len(verbatim),
                          family=len(family), prompt_hits=len(prompt_hits), internal=len(internal),
                          recount={k: v["packed_targets"] for k, v in recounts.items()},
                          seconds=report["seconds"])))


if __name__ == "__main__":
    main()

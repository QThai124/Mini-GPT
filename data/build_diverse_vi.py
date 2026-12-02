"""Prepare a bounded multilingual-source, Vietnamese-language training corpus."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import ahocorasick

from data.build_narrative_corpus import OUT as PREVIOUS, OLD_V3, V2, V3, EVALS, OUTSIDE_SCOPE, rows, title_key
from data.continuation_quality import normalized
from data.diverse_vi_sources import RAW, RECEIPT, supplement, wiki_rows
from data.narrative_intake import file_hash, write_json, write_row
from data.vi_tokenizer import encode_document, load_text_tokenizer

OUT = Path("outputs/diverse-vi-90m")
GOAL = 90_000_000
BASE_MANIFEST_SHA = "a997ac2b71e94949adc68f363ec8213f6b81b97f204874d194f0950c778c9261"


def fingerprint(text):
    return hashlib.blake2b(text.encode(),digest_size=16).digest()


def checked(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def protection():
    matcher = ahocorasick.Automaton()
    excluded, titles, old_paragraphs, short = set(), set(), set(), set()
    for manifest in (Path("outputs/ngay-2/manifest-v1.json"), V2, V3):
        for split, rec in json.loads(manifest.read_bytes())["split"]["files"].items():
            path = Path(rec["file"])
            if manifest == V3:
                path = OLD_V3 / path.name
            for row in rows(checked(path, rec["sha256"])):
                excluded.add(str(row["id"]))
                if split == "train":
                    old_paragraphs.update(fingerprint(normalized(p)) for p in row["text"].splitlines() if len(p)>=90)
                    continue
                titles.add(title_key(row["title"]))
                words=normalized(row["text"]).split()
                for i in range(0,len(words)-15,16):
                    matcher.add_word(" "+" ".join(words[i:i+16])+" ",1)
                for sentence in re.split(r'[.!?…\n]+',row["text"]):
                    if sentence.strip():
                        short.add(fingerprint(normalized(sentence)))
    for path, parts in EVALS.items():
        config=json.loads(Path(path).read_bytes())
        for part in parts:
            for item in config[part]:
                match=normalized(item["prompt"])
                if match:
                    matcher.add_word(" "+match+" ",1)
    matcher.make_automaton()
    return matcher, excluded, titles, old_paragraphs, short


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    prior=json.loads(checked(PREVIOUS/"manifest.json",BASE_MANIFEST_SHA).read_bytes())
    config=prior["tokenizer"]
    tokenizer=load_text_tokenizer(config["file"],expected_sha256=config["sha256"])
    matcher, excluded, titles, old_paragraphs, short=protection()
    # Exclude *all* previously reviewed pages, including rejected variants.
    for record in rows(PREVIOUS/"review.jsonl"):
        if record["id"].startswith("wiki-"):
            excluded.add(record["id"][5:])
    lock=json.loads(RECEIPT.read_bytes())
    source_totals, topic_totals, documents, rejected=Counter(),Counter(),Counter(),Counter()
    seen, retained_ids = set(),set()
    targets=windows=0
    def keep(row, stream, existing=False):
        nonlocal targets,windows
        text=row["text"]
        body=normalized(text)
        key=fingerprint(body)
        ps={fingerprint(normalized(p)) for p in text.splitlines() if len(p)>=90}
        if not existing:
            if key in seen or ps & seen or ps & old_paragraphs:
                rejected["duplicate_text_or_paragraph"]+=1
                return
            if (title_key(row["title"]) in titles or next(matcher.iter(" "+body+" "),None)
                    or (row["source"]=="tatoeba" and key in short)):
                rejected["protected"]+=1
                return
            if OUTSIDE_SCOPE.search(text) or not body:
                rejected["scope"]+=1
                return
        if row["id"] in retained_ids:
            raise ValueError(f"Duplicate row ID: {row['id']}")
        count=len(encode_document(tokenizer,text,config["special_token_ids"]))-1
        row["document_targets"]=count
        retained_ids.add(row["id"])
        seen.update(ps)
        seen.add(key)
        targets+=count
        windows+=(count+255)//256
        source_totals[row["source"]]+=count
        documents[row["source"]]+=1
        topic_totals[row["topic"]]+=count
        write_row(stream,row)

    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/"build"
        (stage/"splits").mkdir(parents=True)
        path=stage/"splits/train.jsonl"
        with path.open("w",encoding="utf-8",newline="\n") as stream:
            for row in rows(checked(Path(prior["split"]["files"]["train"]["file"]),prior["split"]["files"]["train"]["sha256"])):
                keep(dict(row,topic=row["genre"]),stream,True)
            previous_targets=targets
            for kind, record in lock.items():
                for row in supplement(kind,checked(RAW/record["file"],record["sha256"])):
                    keep(row,stream)
                print(kind,targets,len(retained_ids),flush=True)
            milestone=targets//5_000_000
            for row in wiki_rows(excluded):
                keep(row,stream)
                if targets//5_000_000>milestone:
                    milestone=targets//5_000_000
                    print("target tokens",targets,flush=True)
                if targets>=GOAL:
                    break
        stats=dict(targets=targets,new_targets=targets-previous_targets,previous_targets=previous_targets,
                   windows=windows,document_eos=len(retained_ids),ignored_padding=windows*256-targets,
                   tokens_by_source=source_totals,rows_by_source=documents,tokens_by_topic=topic_totals,
                   rejected_passages=rejected)
        files={"train":dict(file=(OUT/"splits/train.jsonl").as_posix(),sha256=file_hash(path),
                           articles=len(retained_ids),expected_targets_with_eos=targets)}
        for split in ("val","test"):
            rec=prior["split"]["files"][split]
            dest=stage/f"splits/{split}.jsonl"
            shutil.copyfile(checked(Path(rec["file"]),rec["sha256"]),dest)
            files[split]=dict(rec,file=(OUT/f"splits/{split}.jsonl").as_posix())
        shutil.copyfile(config["file"],stage/"tokenizer.json")
        write_json(stage/"manifest.json",dict(version=OUT.name,batch_contract=prior["batch_contract"],
                   tokenizer=dict(config,file=(OUT/"tokenizer.json").as_posix()),split=dict(files=files),
                   preceding_manifest_sha256=BASE_MANIFEST_SHA,new_source_lock=lock,
                   other_sources=prior["sources"],private_reference_supplied=False))
        write_json(stage/"stats.json",stats)
        stage.rename(OUT)
        print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

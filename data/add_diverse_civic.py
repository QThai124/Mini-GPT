"""Add Vietnamese civic prose from attributed legal texts to the broad training mix."""
import bz2
import json
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mwparserfromhell

from data.build_diverse_vi import OUT as BASE, checked, fingerprint, protection
from data.build_narrative_corpus import OUTSIDE_SCOPE, normalized, rows
from data.diverse_vi_sources import BAD, RAW
from data.narrative_intake import file_hash, write_json, write_row
from data.scout_wikisource_vi import DIGEST, DUMP
from data.vi_tokenizer import encode_document, load_text_tokenizer

OUT=Path("outputs/diverse-vi-mix")
CIVIC=re.compile(r"giáo dục|văn hóa|văn hoá|di sản|thư viện|du lịch|môi trường|người tiêu dùng|"
                 r"lao động|việc làm|bảo hiểm xã hội|giao thông|đường bộ|đường sắt|trẻ em|"
                 r"người khuyết tật|thể dục|thể thao|bình đẳng giới|sở hữu trí tuệ",re.I)


def civic_pages():
    with bz2.open(checked(RAW/DUMP,DIGEST),"rb") as stream:
        for _,page in ET.iterparse(stream,events=("end",)):
            if not page.tag.endswith("}page"):
                continue
            title=page.findtext("{*}title") or ""
            raw=page.findtext("{*}revision/{*}text") or ""
            if (page.findtext("{*}ns")=="0" and "luật" in title.casefold() and CIVIC.search(title)
                    and re.search(r"\{\{\s*pvcc-cpvn\s*[|}]",raw,re.I)):
                rev=page.findtext("{*}revision/{*}id")
                doc=mwparserfromhell.parse(raw)
                for tag in doc.filter_tags(recursive=False):
                    if str(tag.tag).lower() in ("ref","table","gallery"):
                        doc.replace(tag,"\n",recursive=False)
                for i,line in enumerate(doc.strip_code().splitlines()):
                    clean=line.strip().lstrip(":").strip()
                    clean=re.sub(r"^(?:\d+[.)]|[a-zđ]\))\s+","",clean)
                    if (160<=len(clean)<=3500 and clean[-1] in ".;" and not BAD.search(clean)
                            and sum(c.isalpha() for c in clean)>0.60*len(clean)
                            and not clean.casefold().startswith(("căn cứ","thể loại:"))):
                        yield dict(id=f"civic-{rev}-{i}",source="viwikisource",topic="van_ban_cong",
                                   title=title,url=f"https://vi.wikisource.org/w/index.php?oldid={rev}",
                                   source_license_tag="PVCC-CPVN",text=clean)
            page.clear()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    manifest=json.loads((BASE/"manifest.json").read_bytes())
    stats=json.loads((BASE/"stats.json").read_bytes())
    matcher,_,_,old,short=protection()
    basefile=manifest["split"]["files"]["train"]
    src=checked(Path(basefile["file"]),basefile["sha256"])
    seen=set()
    for row in rows(src):
        seen.update(fingerprint(normalized(p)) for p in row["text"].splitlines() if len(p)>=90)
    tok=load_text_tokenizer(manifest["tokenizer"]["file"],expected_sha256=manifest["tokenizer"]["sha256"])
    docs=added=extra_windows=0
    pages=set()
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/"bundle"
        (stage/"splits").mkdir(parents=True)
        train=stage/"splits/train.jsonl"
        shutil.copyfile(src,train)
        with train.open("a",encoding="utf-8",newline="\n") as stream:
            for r in civic_pages():
                body=normalized(r["text"])
                key=fingerprint(body)
                if key in seen or key in old or key in short or OUTSIDE_SCOPE.search(r["text"]) or next(matcher.iter(" "+body+" "),None):
                    continue
                n=len(encode_document(tok,r["text"],manifest["tokenizer"]["special_token_ids"]))-1
                if added+n>4_000_000:
                    break
                r["document_targets"]=n
                write_row(stream,r)
                seen.add(key)
                pages.add(r["url"])
                added+=n
                docs+=1
                extra_windows+=(n+255)//256
        manifest["version"]=OUT.name
        manifest["civic_source"]={"url":"https://dumps.wikimedia.org/viwikisource/20261101/"+DUMP,"sha256":DIGEST,
                                  "source_license_tag":"PVCC-CPVN"}
        for split,rec in manifest["split"]["files"].items():
            if split!="train":
                shutil.copyfile(checked(Path(rec["file"]),rec["sha256"]),stage/f"splits/{split}.jsonl")
            rec["file"]=(OUT/f"splits/{split}.jsonl").as_posix()
        basefile.update(sha256=file_hash(train),articles=basefile["articles"]+docs,
                        expected_targets_with_eos=basefile["expected_targets_with_eos"]+added)
        shutil.copyfile(manifest["tokenizer"]["file"],stage/"tokenizer.json")
        manifest["tokenizer"]["file"]=(OUT/"tokenizer.json").as_posix()
        stats["targets"]+=added
        stats["new_targets"]+=added
        stats["windows"]+=extra_windows
        stats["ignored_padding"]+=extra_windows*256-added
        stats["document_eos"]+=docs
        if docs:
            stats["tokens_by_source"]["viwikisource"]=added
            stats["rows_by_source"]["viwikisource"]=docs
            stats["tokens_by_topic"]["van_ban_cong"]=added
        stats["civic_distinct_revisions"]=len(pages)
        write_json(stage/"stats.json",stats)
        write_json(stage/"manifest.json",manifest)
        stage.rename(OUT)
    print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

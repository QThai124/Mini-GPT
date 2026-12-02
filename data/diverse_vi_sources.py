"""Read pinned bulk Vietnamese sources. Emit contiguous prose from each page."""
import bz2
import itertools
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import mwparserfromhell
import pyarrow.parquet as pq

from data.narrative_intake import DESIGN, WIKI_DIR, file_hash
from data.wiki_prose import END_SECTIONS, VI_LETTERS

RAW = Path("artifacts/diverse-vi-sources")
RECEIPT = Path("docs/data/diverse-source-lock.json")
BAD = re.compile(r"https?://|www\.|[<>{}|\[\]\ufffd]|(?:\w+@\w+\.\w+)")
STOP = END_SECTIONS | {"nguồn", "external links", "references", "thư mục", "ghi nguồn"}
TOPICS = {
    "sinh_hoc": "loài|sinh vật|động vật|thực vật|sinh học|họ cá|họ chim",
    "khoa_hoc_cong_nghe": "công nghệ|máy tính|phần mềm|kỹ thuật|vật lý|toán học|hóa học|hoá học|thiên văn|vũ trụ",
    "dia_ly_du_lich": "địa lý|địa lí|huyện|thành phố|thị trấn|ngôi làng|dãy núi|quần đảo|du lịch",
    "nghe_thuat_van_hoa": "âm nhạc|ca sĩ|nhạc sĩ|bài hát|album|điện ảnh|bộ phim|nhà văn|tiểu thuyết|kiến trúc|nghệ thuật|văn hóa",
    "the_thao": "thể thao|bóng đá|cầu thủ|vận động viên|giải đấu|thế vận hội",
    "doi_song_xa_hoi": "giáo dục|xã hội|kinh tế|ẩm thực|thực phẩm|giao thông|tôn giáo|chính trị|thương mại",
    "lich_su": "lịch sử|vương triều|triều đại|hoàng đế|di tích",
}
TOPIC_RE = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in TOPICS.items()}


def wiki_articles():
    spec = json.loads(DESIGN.read_bytes())["source"]
    readers = []
    for record in spec["files"]:
        path = WIKI_DIR / record["name"]
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Incorrect shard: {path}")
        readers.append(pq.ParquetFile(path).iter_batches(batch_size=512))
    for batches in itertools.zip_longest(*readers):
        for batch in batches:
            if batch is not None:
                yield from batch.to_pylist()


def topic(row):
    lead = row["title"] + " " + row["text"].split("\n", 1)[0][:400]
    scores = {k: len(regex.findall(lead)) for k, regex in TOPIC_RE.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "chua_phan_loai"


def passages(text):
    lines, size, total = [], 0, 0
    for raw in text.splitlines():
        p = " ".join(unicodedata.normalize("NFC", raw).split())
        if not p:
            continue
        if p.casefold().strip(" =:") in STOP:
            break
        valid = (90 <= len(p) <= 5000 and p[-1] in '.!?…”"’)' and not BAD.search(p)
                 and p[0] not in "*#;:=-" and sum(c.isalpha() for c in p) >= len(p)*0.55
                 and sum(c in VI_LETTERS for c in p.lower()) >= len(p)*0.023)
        if lines and (not valid or size+len(p)>4700):
            if size >= 260:
                yield "\n".join(lines)
                total += size
            lines, size = [], 0
            if total >= 18000:
                return
        if valid:
            lines.append(p)
            size += len(p)+1
    if lines and size >= 260:
        yield "\n".join(lines)


def supplement(kind, path):
    if kind == "tatoeba":
        with bz2.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != 6:
                    continue
                sid, lang, text, author, _, _ = fields
                if (lang == "vie" and author not in ("", r"\N") and 5 <= len(text.split()) <= 70
                        and not BAD.search(text) and any(c in VI_LETTERS for c in text.lower())
                        and text[-1] in '.!?…”"'):
                    yield dict(id="tatoeba-"+sid,title=sid,text=text,author=author,source=kind,
                               url="https://tatoeba.org/en/sentences/show/"+sid,topic="cau_vi_du")
        return
    domain = "vi.wikibooks.org" if kind=="viwikibooks" else "vi.wikivoyage.org"
    with bz2.open(path, "rb") as stream:
        for _, page in ET.iterparse(stream,events=("end",)):
            if not page.tag.endswith("}page"):
                continue
            if page.findtext("{*}ns")=="0" and page.find("{*}redirect") is None:
                title=page.findtext("{*}title")
                rev=page.findtext("{*}revision/{*}id")
                raw=page.findtext("{*}revision/{*}text") or ""
                if len(raw)>240 and not re.search(r"(?i)(?:copyvio|vi phạm bản quyền|fair use)",raw):
                    doc=mwparserfromhell.parse(raw)
                    for tag in doc.filter_tags(recursive=False):
                        if str(tag.tag).lower() in ("ref","gallery","table","math","code","pre","syntaxhighlight"):
                            doc.replace(tag,"\n",recursive=False)
                    plain=doc.strip_code(normalize=True,collapse=False)
                    for n,body in enumerate(passages(plain)):
                        yield dict(id=f"{kind}-{rev}-{n}",title=title,text=body,source=kind,
                                   topic="giao_trinh" if kind=="viwikibooks" else "cam_nang_du_lich",
                                   url=f"https://{domain}/w/index.php?oldid={rev}")
            page.clear()


def wiki_rows(excluded):
    for row in wiki_articles():
        sid = row["id"]
        if (sid in excluded or len(row["text"]) < 500 or not row["url"].startswith("https://vi.wikipedia.org/wiki/")
                or unquote(row["url"].split("/wiki/",1)[1]).replace("_"," ") != row["title"].replace("_"," ")):
            continue
        label = None
        for n, body in enumerate(passages(row["text"])):
            if label is None:
                label = topic(row)
            yield dict(id=f"widewiki-{sid}-{n}",article_id=sid,title=row["title"],url=row["url"],
                       text=body,source="wikimedia/wikipedia",topic=label)

"""Extract four attributed pre-1920 stories for a separate proofreading queue."""
import bz2
import xml.etree.ElementTree as ET

import mwparserfromhell

from data.diverse_vi_sources import RAW
from data.narrative_intake import file_hash, write_row

WORKS = {"Sống chết mặc bay", "Con người Sở Khanh", "Nước đời lắm nỗi", "Câu chuyện thương tâm"}
DUMP = "viwikisource-20261101-pages-articles.xml.bz2"
DIGEST = "2f6fc5f4f9e781c017ec8598b5bc052228f00ec365007dc05f8458d8f2cc01c0"


def main():
    source=RAW/DUMP
    if file_hash(source)!=DIGEST:
        raise ValueError("Incorrect Wikisource dump")
    result=[]
    with bz2.open(source,"rb") as stream:
        for _,page in ET.iterparse(stream,events=("end",)):
            if not page.tag.endswith("}page"):
                continue
            title=page.findtext("{*}title")
            if title in WORKS and page.findtext("{*}ns")=="0":
                doc=mwparserfromhell.parse(page.findtext("{*}revision/{*}text"))
                templates={str(t.name).strip():t for t in doc.filter_templates(recursive=False)}
                license_tag=next(k for k in ("PVCC-cũ","PD-old-80") if k in templates)
                head=templates["đầu đề"]
                author=str(head.get("tác giả").value).strip()
                if author!="Phạm Duy Tốn" or str(head.get("dịch giả").value).strip():
                    raise ValueError("Unexpected work or translator")
                body=templates["văn"].get("1").value
                for t in body.filter_templates(recursive=False):
                    if str(t.name).strip() not in {"ba sao","văn"}:
                        raise ValueError("Unknown nested template")
                    # Decorative break or editorial issue/date footer.
                    body.replace(t,"\n\n",recursive=False)
                for tag in body.filter_tags():
                    if str(tag.tag).casefold()=="ref":
                        body.remove(tag)
                rid=page.findtext("{*}revision/{*}id")
                result.append(dict(title=title,author=author,year=str(head.get("năm").value).strip(),
                                   url=f"https://vi.wikisource.org/w/index.php?oldid={rid}",
                                   source_license_tag=license_tag,proofreading=str(templates["Chất lượng vk"].get("1").value),
                                   text=body.strip_code().strip(),in_training=False))
            page.clear()
            if len(result)==len(WORKS):
                break
    if {r["title"] for r in result} != WORKS:
        raise ValueError("Missing source work")
    with (RAW/"literature-review.jsonl").open("w",encoding="utf-8",newline="\n") as stream:
        for record in result:
            write_row(stream,record)


if __name__=="__main__":
    main()

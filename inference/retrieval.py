"""Offline source retrieval. Returned prose is quoted evidence, never invented answers."""
import hashlib
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import quote

STOP = set("la gi cua co va cac mot nhung cho o duoc nay do hay nhu ve voi thi ai bao nhieu the nao tai sao toi ban hay cho biet xin hoi".split())
CURRENT = ("hom nay", "hien nay", "moi nhat", "bay gio", "truc tiep", "du bao thoi tiet", "gia bitcoin", "ty gia")


def normalize(text):
    text=unicodedata.normalize("NFD",text.casefold().replace("đ","d"))
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))))


def terms(text):
    return list(dict.fromkeys(t for t in normalize(text).split() if t not in STOP and len(t)>1))[:24]


def introduction_aliases(text):
    prefix=re.split(r'\(|,| là ',text.casefold(),maxsplit=1)[0]
    parts=re.split(r'\s+(?:hay|hoặc|còn gọi là)\s+',prefix)
    return {normalize(part.strip()) for part in parts if 1<len(part.strip())<=100} if len(parts)>1 else set()


class ReferenceSearch:
    def __init__(self, folder):
        self.folder=Path(folder).resolve()
        self.meta=json.loads((self.folder/"index.json").read_text(encoding="utf-8"))
        if self.meta.get("format")!="mini-gpt-reference-v3":raise ValueError("Unsupported reference index")
        self.database=self.folder/"knowledge.sqlite"
        with self.database.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=self.meta["database_sha256"]:raise ValueError("Reference index checksum mismatch")

    def search(self, query, *, limit=3):
        if not isinstance(query,str) or not query.strip() or len(query)>800:
            raise ValueError("Nhập câu hỏi từ 1 đến 800 ký tự.")
        if type(limit) is not int or not 1<=limit<=5:raise ValueError("limit must be 1..5")
        base={"mode":"quoted_reference_search","query":query,"corpus_date":self.meta['corpus_date'],
              "sources":[],"model_generated":False,'index_sha256':self.meta['database_sha256']}
        norm=normalize(query)
        if any(p in norm for p in CURRENT) or any(int(y)>2023 for y in re.findall(r"\b20\d{2}\b",norm)):
            return {**base,"status":"needs_current_source","text":"Kho tài liệu này chốt năm 2023, không đủ để xác nhận thông tin hiện tại. Hãy tra nguồn cập nhật cho câu hỏi này."}
        words=terms(query)
        if not words:return {**base,"status":"not_found","text":"Hãy nhập tên hoặc chủ đề cụ thể cần tra cứu."}
        expression=" OR ".join('"'+word+'"' for word in words)
        uri="file:"+quote(self.database.as_posix(),safe="/:")+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as connection:
            topic=re.sub(r'^(?:cho biet|tim hieu ve|gioi thieu ve|thong tin ve) ','',norm)
            topic=re.sub(r' (?:la gi|la ai)$','',topic)
            exact=connection.execute('SELECT p.article_id,p.title,p.url,p.body,0 FROM articles a JOIN passages p ON p.rowid=a.first_passage WHERE a.title_norm IN (?,?)',(topic,norm)).fetchall()
            accented_topic=re.sub(r'\s+(?:là gì|là ai|la gi|la ai)[\s?!.]*$','',query.casefold()).strip(' ?!.,')
            accented=[row for row in exact if row[1].casefold()==accented_topic]
            if accented:exact=accented
            if not exact:
                exact=connection.execute('SELECT p.article_id,p.title,p.url,p.body,0 FROM aliases x JOIN articles a ON a.article_id=x.article_id JOIN passages p ON p.rowid=a.first_passage WHERE x.alias_norm=?',(topic,)).fetchall()
            candidates=exact or connection.execute("SELECT article_id,title,url,body,bm25(passages,0,0,0,0,2,1) FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,0,0,0,2,1) LIMIT 160",(expression,)).fetchall()
        accepted=[]
        for article_id,title,url,body,rank in candidates:
            body_words=set(normalize(title+" "+body).split())
            matched=[w for w in words if w in body_words]
            coverage=len(matched)/len(words)
            title_words=set(normalize(title).split())
            exact_title=normalize(title) in (norm,topic)
            normalized_body=normalize(body)
            aliases=introduction_aliases(body)
            explicit_alias=' '.join(words) in aliases and len(aliases)>1
            adjacent=sum(' '.join(words[i:i+2]) in normalize(title)+' '+normalized_body for i in range(len(words)-1))
            if not (exact_title or explicit_alias) and (coverage<(1.0 if len(words)<=4 else 0.8) or len(words)==1 or adjacent==0):continue
            # Short topic queries must occur as a phrase, not unrelated homophones.
            if not exact_title and len(words)<=3 and ' '.join(words) not in normalize(title)+' '+normalized_body:continue
            score=-rank*(0.5+coverage)+(20 if exact_title else 10 if explicit_alias else 0)+adjacent
            accepted.append((score,{"article_id":article_id,"title":title,"url":url,
                         "excerpt":body,"matched_terms":matched,"coverage":coverage}))
        selected=[];seen=set()
        for _,result in sorted(accepted,key=lambda x:-x[0]):
            if result['article_id'] in seen:continue
            seen.add(result['article_id']);selected.append(result)
            if len(selected)==limit:break
        if not selected:
            return {**base,"status":"not_found","text":"Chưa tìm thấy đoạn tài liệu đủ phù hợp trong kho cục bộ. Tôi không có căn cứ để tự tạo câu trả lời; hãy thử tên chủ đề cụ thể hơn."}
        text=["Các đoạn trích từ tài liệu đã lưu (Wikipedia 2023):"]
        for i,r in enumerate(selected,1):text += [f"\n[{i}] {r['title']}",r['excerpt'],r['url']]
        return {**base,"status":"found","sources":selected,"text":"\n".join(text)}

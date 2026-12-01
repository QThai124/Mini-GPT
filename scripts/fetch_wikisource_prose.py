"""Collect bounded attributed prose pages with revision-pinned local receipts."""
from html.parser import HTMLParser
from pathlib import Path
import hashlib,json,time,urllib.parse,urllib.request,urllib.error

ROOT=Path('runs/continuation-recovery-20261129/wikisource')
UA='MiniGPTCourse/1.0 (educational Vietnamese prose corpus audit)'


class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__();self.table=0;self.p=False;self.skip=0;self.parts=[];self.rows=[]
    def handle_starttag(self,tag,attrs):
        if tag=='table':self.table+=1
        if tag in ('sup','style','script'):self.skip+=1
        if tag=='p' and not self.table:self.p=True;self.parts=[]
        if tag=='br' and self.p:self.parts.append('\n')
    def handle_endtag(self,tag):
        if tag=='p' and self.p:
            text=''.join(self.parts).strip()
            if text:self.rows.append(text)
            self.p=False
        if tag=='table':self.table=max(0,self.table-1)
        if tag in ('sup','style','script'):self.skip=max(0,self.skip-1)
    def handle_data(self,data):
        if self.p and not self.skip:self.parts.append(data)


def fetch(title):
    key=hashlib.sha256(title.encode()).hexdigest();path=ROOT/'raw'/f'{key}.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    params=urllib.parse.urlencode(dict(action='parse',page=title,prop='text|links|revid|categories',format='json'))
    url='https://vi.wikisource.org/w/api.php?'+params
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':UA}),timeout=40) as f:d=json.load(f)
            break
        except urllib.error.HTTPError as exc:
            if exc.code!=429 or attempt==3:raise
            delay=max(30,int(exc.headers.get('Retry-After','30')))
            print('rate limit; waiting',delay,'seconds',flush=True);time.sleep(delay)
    path.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8');time.sleep(2)
    return d


def main():
    (ROOT/'raw').mkdir(parents=True,exist_ok=True)
    index=fetch('Tác gia:Thạch Lam')['parse']
    queue=[(r['*'],'Thạch Lam',r['*']) for r in index['links'] if r['ns']==0 and 'exists' in r and not r['*'].startswith('Luật ')]
    queue += [(t,'Vũ Trọng Phụng',t) for t in ['Số đỏ','Giông tố','Vỡ đê']]
    seen=set();rows=[];errors=[];count=0
    while queue and count<150:
        title,author,work=queue.pop(0)
        if title in seen:continue
        seen.add(title);d=fetch(title);count+=1
        if 'parse' not in d:errors.append({'title':title,'error':d});continue
        p=d['parse'];html=p['text']['*'];parser=Paragraphs();parser.feed(html)
        paragraphs=[t for t in parser.rows if not any(x in t for x in ['Tác phẩm này thuộc','Theo Điều 27','Ngoài ra, một tác phẩm','URAA','Lấy từ “','Bản quyền','Tác phẩm này chưa hoàn thành'])]
        text='\n\n'.join(paragraphs)
        if len(text)>=600:
            rows.append(dict(id=str(p['pageid']),title=p['title'],author=author,work=work,revision=p['revid'],
                url=f"https://vi.wikisource.org/w/index.php?oldid={p['revid']}",text=text,
                categories=[c['*'] for c in p.get('categories',[])],raw_html_sha256=hashlib.sha256(html.encode()).hexdigest()))
        for link in p['links']:
            if link['ns']==0 and 'exists' in link and link['*'].startswith(work+'/') and 'Phụ lục' not in link['*']:
                queue.append((link['*'],author,work))
        if count%10==0:print('pages',count,'prose',len(rows),'characters',sum(len(r['text']) for r in rows),flush=True)
    with (ROOT/'prose.jsonl').open('x',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (ROOT/'source.json').write_text(json.dumps(dict(pages=count,prose_pages=len(rows),errors=errors,
        attribution='Thạch Lam, Vũ Trọng Phụng and Vietnamese Wikisource contributors; original titles and revision URLs retained.',
        website_terms='https://vi.wikisource.org/wiki/Wikisource:Bản_quyền',
        license_note='Wikisource public-domain prose with site CC BY-SA notices; retain original page categories and revision evidence. No universal claim about arbitrary web novels.',
        extraction='Paragraph elements outside tables; citation superscripts and explicit footer notices excluded. Full raw API responses retained for verification.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',len(rows),sum(len(r['text']) for r in rows),flush=True)


if __name__=='__main__':main()

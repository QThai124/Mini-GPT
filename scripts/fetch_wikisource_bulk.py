"""Batch-fetch native literary source, preserving raw revisions and templates."""
from pathlib import Path
import hashlib,json,time,urllib.parse,urllib.request,urllib.error,re
import mwparserfromhell

ROOT=Path('runs/continuation-recovery-20261129/wikisource-bulk')


def fetch(titles):
    key=hashlib.sha256('|'.join(titles).encode()).hexdigest();path=ROOT/f'{key}.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    params=dict(action='query',prop='revisions',rvprop='ids|content',rvslots='main',titles='|'.join(titles),format='json',redirects=1)
    url='https://vi.wikisource.org/w/api.php?'+urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'MiniGPTCourse/1.0 (educational corpus audit)'}),timeout=60) as f:d=json.load(f)
            break
        except urllib.error.HTTPError as e:
            if e.code!=429 or attempt==3:raise
            time.sleep(max(30,int(e.headers.get('Retry-After','30'))))
    if 'query' not in d:raise ValueError(d)
    path.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8');time.sleep(3)
    return d


def source_text(page):return page['revisions'][0]['slots']['main']['*']


def clean(wikitext):
    code=mwparserfromhell.parse(wikitext)
    # Unwrap inner drop-caps before their outer prose container. Otherwise the
    # stale inner node disappears with its parent and its letter is stripped.
    for template in reversed(list(code.filter_templates(recursive=True))):
        name=str(template.name).strip().casefold()
        if name in ['văn','van','text','drop cap','dropcap'] and template.has(1):
            try:code.replace(template,str(template.get(1).value))
            except ValueError:pass
    for link in list(code.filter_wikilinks()):
        if ':' in str(link.title):
            try:code.remove(link)
            except ValueError:pass
    for tag in list(code.filter_tags()):
        if str(tag.tag).lower() in ['ref','references','noinclude']:
            try:code.remove(tag)
            except ValueError:pass
    text=code.strip_code(normalize=True,collapse=True)
    text=re.sub(r'\n[ \t]+','\n',text)
    return re.sub(r'\n{3,}','\n\n',text).strip()


def main():
    ROOT.mkdir(exist_ok=True)
    initial=fetch(['Tác gia:Nam Cao','Tắt đèn','Tác gia:Vũ Trọng Phụng'])
    wanted={}
    for page in initial['query']['pages'].values():
        if 'missing' in page:continue
        title=page['title'];author=title.removeprefix('Tác gia:') if title.startswith('Tác gia:') else 'Ngô Tất Tố'
        for link in mwparserfromhell.parse(source_text(page)).filter_wikilinks():
            target=str(link.title).strip().split('#')[0]
            if target.startswith('/'):target=title+target
            if not target or ':' in target or target.startswith(('Luật ','Wikisource','/')):continue
            if title=='Tắt đèn' and not target.startswith('Tắt đèn/'):continue
            if target=='Làm đĩ':continue
            wanted[target]=(author,'Tắt đèn' if title=='Tắt đèn' else target)
    queue=list(wanted);pages=[];seen=set()
    while queue and len(seen)<200:
        batch=[t for t in queue[:40] if t not in seen];queue=queue[40:]
        if not batch:continue
        seen.update(batch);d=fetch(batch)
        for page in d['query']['pages'].values():
            if 'missing' in page:continue
            title=page['title'];author,work=wanted.get(title,('Unknown',title));raw=source_text(page);text=clean(raw)
            if len(text)>=1000:
                pages.append(dict(id=str(page['pageid']),title=title,author=author,work=work,revision=page['revisions'][0]['revid'],
                    url=f"https://vi.wikisource.org/w/index.php?oldid={page['revisions'][0]['revid']}",text=text,
                    raw_wikitext_sha256=hashlib.sha256(raw.encode()).hexdigest()))
            for link in mwparserfromhell.parse(raw).filter_wikilinks():
                target=str(link.title).strip().split('#')[0]
                if target.startswith('/'):target=title+target
                if target.startswith(work+'/') and ':' not in target and target not in seen:
                    wanted[target]=(author,work);queue.append(target)
        print('requested',len(seen),'prose',len(pages),'characters',sum(len(p['text']) for p in pages),flush=True)
    with (ROOT/'prose.jsonl').open('x',encoding='utf-8') as f:
        for p in pages:f.write(json.dumps(p,ensure_ascii=False)+'\n')
    (ROOT/'source.json').write_text(json.dumps(dict(requested=len(seen),pages=len(pages),
        source='vi.wikisource.org',authors=sorted({p['author'] for p in pages}),
        attribution='Original authors and Wikisource contributors; per-row revision URL.',
        extraction='Batched MediaWiki revisions; unwrap prose/drop-cap templates, strip remaining markup with mwparserfromhell; raw responses retained.',
        limitations='Transcriptions can retain typos and historical vocabulary; no invented source text.'),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()

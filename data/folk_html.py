"""Source-preserving extraction for two inspected Digitizing Vietnam books."""
import json
import re
import unicodedata
from urllib.parse import urlencode
from data.news_html import ArticleParser, Node

BOOKS={
    'vietnam':('https://www.digitizingvietnam.com/vi/our-collections/vietnamese-folk-literature/truyen-co-tich-viet-nam',201),
    'cham':('https://www.digitizingvietnam.com/vi/our-collections/vietnamese-folk-literature/truyen-co-dan-gian-cham',58),
}


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC',text).split())


def story_index(html,collection):
    base,count=BOOKS[collection]
    parser=ArticleParser();parser.feed(html)
    chunks=[]
    for node in parser.nodes:
        text=node.text()
        if node.tag=='script' and text.startswith('self.__next_f.push([1,'):
            value=json.loads(text[text.index('(')+1:-1])
            if len(value)!=2 or not isinstance(value[1],str):raise ValueError('Unexpected page data')
            chunks.append(value[1])
    flight=''.join(chunks);entries={};decoder=json.JSONDecoder()
    # JSON object order differs between the two books. Never execute page code.
    for match in re.finditer(r'\{',flight):
        try:obj,_=decoder.raw_decode(flight,match.start())
        except json.JSONDecodeError:continue
        if obj.get('kind')!='story':continue
        n=obj.get('number');muc=obj.get('muc');title=obj.get('title')
        if type(n)!=int or muc!=f'truyen-{n}' or not isinstance(title,str) or not title.strip():
            raise ValueError('Unexpected story identity')
        entry=dict(collection=collection,number=n,muc=muc,title=title,url=base+'?'+urlencode({'muc':muc}),kind='story')
        if n in entries and entries[n]!=entry:raise ValueError('Conflicting story metadata')
        entries[n]=entry
    if set(entries)!=set(range(1,count+1)):raise ValueError('Incomplete book inventory')
    return [entries[i] for i in range(1,count+1)]


def extract_story(html,entry):
    parser=ArticleParser();parser.feed(html)
    articles=[n for n in parser.nodes if n.tag=='article']
    if len(articles)!=1:raise ValueError('Expected one story article')
    article=articles[0];body=[n for n in parser.nodes if article in n.ancestors()]
    removed=[];paragraphs=[];tail=None;quoted_blocks=[];division_heading=None

    def inline(node):
        if isinstance(node,str):return node
        if node.tag=='button':
            label=node.attrs.get('aria-label','')
            if re.fullmatch(r'Chú thích \d+',label) and node.text().strip().isdigit():
                removed.append(dict(label=label,text=node.text()));return ''
            raise ValueError('Unrecognized interactive content within narrative')
        if node.tag in ('script','style','img','iframe','div','ul','ol','table'):
            raise ValueError('Non-prose or nested block inside narrative')
        return ''.join(inline(part) for part in node.parts)

    headings=[n for n in body if n.tag=='h2']
    expected=normalize(f"{entry['number']}. {entry['title']}")
    if len(headings)!=1 or normalize(inline(headings[0]))!=expected:
        raise ValueError('Story heading does not match requested inventory entry')
    heading_footnotes=removed.copy();removed.clear()
    started=False
    for node in article.parts:
        if isinstance(node,str):
            if node.strip():raise ValueError('Unstructured text outside narrative blocks')
            continue
        if node is headings[0]:started=True;continue
        if node.tag=='h1' and not started and division_heading is None:
            # The Vietnamese book places its part heading before the story.
            old_removed=removed.copy();removed.clear()
            title=normalize(inline(node))
            if not re.fullmatch(r'[IVX]+\. .+',title):raise ValueError('Unknown division heading')
            division_heading=dict(text=title,removed_footnote_markers=removed.copy())
            removed[:]=old_removed
            continue
        if not started:raise ValueError('Unexpected block before story heading')
        if node.tag in ('h3','h4','h5','h6'):
            title=normalize(node.text()).casefold().rstrip(':')
            if title not in ('khảo dị','chú thích'):raise ValueError('Unknown story subsection: '+title)
            tail=title;break
        if node.tag=='section' and node.attrs.get('aria-label')=='Chú thích':
            tail='chú thích';break
        if node.tag=='p':
            if any(n is not node and n.tag=='p' for n in node.ancestors()):raise ValueError('Nested paragraph')
            text=normalize(inline(node))
            if text:paragraphs.append(text)
        elif (node.tag=='div' and {'bg-branding-gray','rounded-lg','p-4'}
              <=set(node.attrs.get('class','').split())):
            lines=[]
            for child in node.parts:
                if isinstance(child,str):
                    if child.strip():raise ValueError('Unstructured quotation text')
                    continue
                if child.tag!='div' or child.attrs:
                    raise ValueError('Unknown quotation line layout')
                # Each observed child div is one displayed verse/quotation line.
                text=normalize(''.join(inline(part) for part in child.parts))
                if not text:raise ValueError('Empty quotation line')
                lines.append(text)
            if not lines:raise ValueError('Empty quotation block')
            quoted_blocks.append(dict(paragraph_start=len(paragraphs),lines=lines))
            paragraphs.extend(lines)
        else:
            raise ValueError('Unknown story block: '+node.tag)
    if not paragraphs or sum(map(len,paragraphs))<200:raise ValueError('Empty or incomplete story body')
    source='\n'.join(paragraphs)
    return dict(title=entry['title'],paragraphs=paragraphs,text=source,removed_footnote_markers=removed,
                removed_heading_footnote_markers=heading_footnotes,
                division_heading=division_heading,quoted_blocks=quoted_blocks,
                excluded_tail=tail,normalization='HTML entity decoding, NFC and whitespace; preserve displayed quotation lines; remove labelled footnote buttons; stop before variant/commentary/footnotes. No language rewriting.')

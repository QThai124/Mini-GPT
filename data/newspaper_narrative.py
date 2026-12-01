"""Source-ordered prose from inspected newspaper section layouts.

This is an extraction boundary, not a quality/admission classifier. Unknown
body blocks fail for review instead of silently dropping connecting text.
"""
from datetime import datetime
import hashlib
import re
import unicodedata
from data.news_html import ArticleParser, body_paragraphs
from data.vnexpress_prose import canonical_article_url

SECTIONS={
    'household':('1003819','/doi-song/to-am','Tổ ấm'),
    'journey':('1003315','/du-lich/dau-chan','Dấu chân'),
    'opinion_culture':('1004935','/goc-nhin/van-hoa-loi-song','Văn hóa & lối sống'),
    'opinion_legacy':('1003450','/goc-nhin','Góc nhìn'),
}
# Exact normalized publisher appeal paragraphs observed after the narrative
# in articles 5149280 and 5146809. A new box is not presumed to be an appeal.
REVIEWED_APPEAL_SHA256=frozenset({
    '5e10bfd4d9de9ee09c6c56e46a5acb2a3af09f57e7eccf21c2e129865ffcee33',
    '86b37c2f4005bba2f5bef31d6d219eedd5e844592cc51236c678f3b766b8991a',
})

def normal(text):return ' '.join(unicodedata.normalize('NFC',text).split())
def digest(text):return hashlib.sha256(text.encode('utf8')).hexdigest()
def classes(node):return node.attrs.get('class','').split()
def only(values,label):
    if len(values)!=1 or not values[0]:raise ValueError('Missing or ambiguous '+label)
    return values[0]

def inspected_video_figure(node,article_id):
    """Recognize the observed player/caption layout, never arbitrary figure prose."""
    if node.tag!='figure' or set(classes(node))!={'item_slide_show','clearfix'}:return False
    parts=[p for p in node.parts if not isinstance(p,str) or p.strip()]
    if len(parts)!=2 or any(isinstance(p,str) for p in parts):return False
    player,caption=parts
    vid=player.attrs.get('data-vid','')
    if (player.tag!='div' or 'box_embed_video_parent' not in classes(player)
            or not re.fullmatch(r'[0-9]+',vid)
            or player.attrs.get('id')!='video_parent_'+vid
            or player.attrs.get('data-articleoriginal')!=article_id
            or caption.tag!='figcaption' or classes(caption)!=['desc_cation']):return False
    videos=[];titles=[]
    def valid_player(n):
        if n.tag not in {'div','img','video'}:return False
        if n.tag=='video':videos.append(n)
        if 'parser_title' in classes(n):titles.append(n)
        for part in n.parts:
            if isinstance(part,str):
                if part.strip() and 'parser_title' not in classes(n):return False
            elif not valid_player(part):return False
        return True
    if not valid_player(player) or len(videos)!=1 or len(titles)!=1:return False
    if videos[0].attrs.get('id')!='media-video-'+vid:return False
    caption_parts=[p for p in caption.parts if not isinstance(p,str) or p.strip()]
    if (len(caption_parts)!=1 or isinstance(caption_parts[0],str)
            or caption_parts[0].tag!='div' or classes(caption_parts[0])!=['inner_caption']):return False
    inner=caption_parts[0]
    ps=[p for p in inner.parts if not isinstance(p,str) or p.strip()]
    if not ps or any(isinstance(p,str) or p.tag!='p' or classes(p)!=['Image'] for p in ps):return False
    def valid_caption(n):
        return all(isinstance(p,str) or (p.tag in {'a','em','strong','b','i','span','br'} and valid_caption(p))
                   for p in n.parts)
    return all(valid_caption(p) for p in ps)

def extract_narrative_article(html,expected_url,section,expected_title=None):
    if section not in SECTIONS:raise ValueError('Unreviewed section')
    category,path,label=SECTIONS[section]
    url=canonical_article_url(expected_url)
    if url is None:raise ValueError('Invalid article URL')
    aid=re.search(r'-(\d+)\.html$',url).group(1)
    parser=ArticleParser();parser.feed(html);parser.close()
    def meta(key):return only([n.attrs.get('content') for n in parser.nodes
                              if n.tag=='meta' and n.attrs.get('name')==key],key)
    canonical=only([n.attrs.get('href') for n in parser.nodes
                    if n.tag=='link' and n.attrs.get('rel')=='canonical'],'canonical')
    if (canonical_article_url(canonical) is None
            or re.search(r'-(\d+)\.html$',canonical).group(1)!=aid
            or meta('tt_article_id')!=aid):raise ValueError('Article identity mismatch')
    if meta('tt_category_id')!=category:raise ValueError('Article section mismatch')
    breadcrumbs=[n for n in parser.nodes if n.tag=='a' and any('breadcrumb' in classes(a) for a in n.ancestors())]
    if not any(normal(n.text())==label and n.attrs.get('href') in {path,'https://vnexpress.net'+path}
               for n in breadcrumbs):raise ValueError('Section breadcrumb mismatch')
    title=only([normal(n.text()) for n in parser.nodes if n.tag=='h1' and 'title-detail' in classes(n)],'headline')
    if expected_title is not None and title!=normal(expected_title):raise ValueError('Headline mismatch')
    published=meta('pubdate')
    if datetime.fromisoformat(published).tzinfo is None:raise ValueError('Publication date lacks timezone')
    root=only([n for n in parser.nodes if 'fck_detail' in classes(n)],'body root')
    paragraphs,excluded=body_paragraphs(html,'vnexpress.net')
    appeals=[];widgets=[];lead_nodes=[]
    children=[n for n in root.parts if not isinstance(n,str)]
    for n in root.parts:
        if isinstance(n,str):
            if n.strip():raise ValueError('Unaccounted body text outside a paragraph')
            continue
        if n.tag=='p':
            if 'description' in classes(n):lead_nodes.append(n)
            continue
        if n.tag=='h1' and 'title-detail' in classes(n):continue
        if n.tag=='figure' and 'tplCaption' in classes(n):continue
        if inspected_video_figure(n,aid):continue
        # One observed video layout centers a single figure in a wrapper.
        # Do not extend this to arbitrary centered prose or mixed containers.
        if n.tag=='div' and n.attrs=={'style':'text-align:center'}:
            parts=[p for p in n.parts if not isinstance(p,str) or p.strip()]
            if (len(parts)==1 and not isinstance(parts[0],str) and parts[0].tag=='figure'
                    and 'item_slide_show' in classes(parts[0])):continue
            # One inspected article places a normal narrative paragraph after
            # its player in this wrapper. body_paragraphs retains it in order.
            if (len(parts)>1 and not isinstance(parts[0],str)
                    and inspected_video_figure(parts[0],aid)
                    and all(not isinstance(p,str) and p.tag=='p' and classes(p)==['Normal']
                            for p in parts[1:])):continue
        if (n.tag=='div' and 'info-detail-tg' in classes(n)
                and n.attrs.get('data-campaign')=='Box-TacGia'
                and section in {'opinion_culture','opinion_legacy'}):continue
        if n.tag=='span' and n.attrs.get('id')=='article-end' and not n.text().strip():continue
        if n.tag=='div' and 'box_brief_info' in classes(n):
            ps=[p for p in parser.nodes if p.tag=='p' and n in p.ancestors()]
            if len(ps)!=1 or digest(normal(ps[0].text())) not in REVIEWED_APPEAL_SHA256:
                raise ValueError('Unreviewed information box')
            # Only a paragraph and the explicit donation widget are supported.
            for part in n.parts:
                if isinstance(part,str):
                    if part.strip():raise ValueError('Unaccounted information-box text')
                elif part is not ps[0] and part.attrs.get('data-component-type')!='quy_hy_vong':
                    raise ValueError('Unreviewed information-box child')
            appeals.append((n,normal(ps[0].text())))
            continue
        if n.tag=='div' and n.attrs.get('data-component-type')=='quy_hy_vong':
            widgets.append(n);continue
        if (n.tag=='div' and n.attrs.get('data-component-type') in {'slide_new','tin_xemthem','widget_hope'}
                and not n.text().strip()):continue
        if n.tag=='div' and n.attrs.get('id')=='chat-box-input-container-id' and not n.text().strip():continue
        raise ValueError('Unsupported body block: '+n.tag)
    if len(appeals)>1:raise ValueError('Multiple publisher appeals')
    if widgets and not appeals:raise ValueError('Donation widget lacks a reviewed tail')
    if appeals:
        node,text=appeals[0]
        if not paragraphs or paragraphs[-1]!=text or text in paragraphs[:-1]:
            raise ValueError('Publisher appeal interrupts narrative')
        if any(children.index(w)<children.index(node) for w in widgets):
            raise ValueError('Donation widget interrupts narrative')
        paragraphs.pop();excluded.append(text)
    if len(lead_nodes)>1:raise ValueError('Ambiguous article lead')
    lead_disposition='absent'
    if lead_nodes:
        lead=lead_nodes[0]
        raw_parts=[p for p in lead.parts if not isinstance(p,str) or p.strip()]
        if raw_parts and not isinstance(raw_parts[0],str) and 'location-stamp' in classes(raw_parts[0]):
            raw_parts=raw_parts[1:]
        lead_text=normal(''.join(p if isinstance(p,str) else p.text() for p in raw_parts))
        if not lead_text or not paragraphs or paragraphs[0]!=lead_text:
            raise ValueError('Lead is not the opening narrative paragraph')
        lead_disposition='preserved_in_source_order'
        if lead_text in paragraphs[1:]:
            paragraphs.pop(0);excluded.append(lead_text);lead_disposition='exact_body_duplicate_removed'
    if not paragraphs or len(set(paragraphs))!=len(paragraphs):raise ValueError('Empty or repeated narrative')
    spans=[];offset=0
    for p in paragraphs:spans.append([offset,offset+len(p)]);offset+=len(p)+1
    text='\n'.join(paragraphs)
    return dict(url=url,canonical=canonical,article_id=aid,title=title,published=published,
        section=section,section_label=label,source_kind='newspaper_prose',paragraphs=paragraphs,
        paragraph_spans=spans,text=text,text_sha256=digest(text),excluded_paragraphs=excluded,
        lead_disposition=lead_disposition,reviewed_appeal_removed=bool(appeals),
        extraction_policy='newspaper_narrative_inspected_blocks_v1',accepted_for_training=False)

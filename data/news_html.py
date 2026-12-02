"""Verified crawl captures and conservative body-paragraph alignment.

Only observed Vietnamnet/VnExpress layouts are supported. Unknown layouts and
unmatched text fail closed; the extractor never rewrites the FineWeb source.
"""
import base64
import collections
import gzip
import hashlib
import io
import re
import unicodedata
from html.parser import HTMLParser
from data.wiki_prose import normalize_source,prose_windows,line_rejection
from data.fineweb_news import news_line_rejection
from data.dantri_prose import CAPTION,CONTACT,PROMOTION
from data.prose_spacing import dense_spacing_errors


def _gunzip(data,limit):
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        result=stream.read(limit+1)
    if len(result)>limit:raise ValueError('Capture exceeds size limit')
    return result


def _headers(raw):
    return {key.decode('ascii').lower():value.strip().decode('utf-8')
            for line in raw.split(b'\r\n')[1:] if b':' in line
            for key,value in [line.split(b':',1)]}


def _check_digest(data,expected):
    if not expected.startswith('sha1:'):raise ValueError('Unsupported capture digest')
    actual=base64.b32encode(hashlib.sha1(data).digest()).decode().rstrip('=')
    if actual!=expected[5:].rstrip('='):raise ValueError('Capture digest mismatch')


def verified_html(capture,expected,*,encoding='utf-8',max_bytes=8_000_000):
    """Validate the WARC identity and both digests before decoding its payload."""
    record=_gunzip(capture,max_bytes)
    head,remainder=record.split(b'\r\n\r\n',1);headers=_headers(head)
    for key,field in [('warc-record-id','id'),('warc-target-uri','url'),('warc-date','date')]:
        if headers.get(key)!=expected[field]:raise ValueError('Capture identity mismatch: '+field)
    if headers.get('warc-type')!='response':raise ValueError('Not a response capture')
    size=int(headers['content-length'])
    if not 0<size<=max_bytes or len(remainder)<size:raise ValueError('Invalid capture length')
    block=remainder[:size];_check_digest(block,headers['warc-block-digest'])
    http_head,payload=block.split(b'\r\n\r\n',1)
    if not re.match(br'HTTP/\d(?:\.\d)? 200(?: |\r\n)',http_head):raise ValueError('Capture is not HTTP 200')
    _check_digest(payload,headers['warc-payload-digest'])
    http_headers=_headers(http_head)
    # Some historical captures retain Content-Encoding:gzip after the crawler
    # has already decoded the body. Trust the verified payload bytes, not that
    # stale header. Other encodings or chunk framing are not guessed.
    compressed=payload.startswith(b'\x1f\x8b')
    html=_gunzip(payload,max_bytes) if compressed else payload
    if not html.lstrip(b'\xef\xbb\xbf \r\n\t').startswith(b'<'):
        raise ValueError('Verified payload is not recognized HTML')
    return html.decode(encoding,errors='strict'),dict(
        warc_sha256=hashlib.sha256(capture).hexdigest(),html_sha256=hashlib.sha256(html).hexdigest(),
        identity_verified=True,block_digest_verified=True,payload_digest_verified=True,
        stored_payload_gzip=compressed,declared_content_encoding=http_headers.get('content-encoding'))


class Node:
    def __init__(self,tag,attrs,parent):
        self.tag=tag;self.attrs=dict(attrs);self.parent=parent;self.parts=[]
    def text(self):return ''.join(p if isinstance(p,str) else p.text() for p in self.parts)
    def ancestors(self):
        node=self
        while node is not None:
            yield node;node=node.parent


class ArticleParser(HTMLParser):
    VOID={'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}
    CLOSE_P={'p','div','table','ul','ol','h1','h2','h3','h4','h5','h6','section','article','blockquote'}
    def __init__(self):
        super().__init__(convert_charrefs=True);self.root=Node('root',[],None);self.current=self.root;self.nodes=[]
    def handle_starttag(self,tag,attrs):
        if tag in self.CLOSE_P:
            paragraph=next((n for n in self.current.ancestors() if n.tag=='p'),None)
            if paragraph is not None:self.current=paragraph.parent
        node=Node(tag,attrs,self.current);self.current.parts.append(node);self.nodes.append(node)
        if tag=='br':self.current.parts.append('\u2029')
        elif tag not in self.VOID:self.current=node
    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs)
        if tag not in self.VOID:self.handle_endtag(tag)
    def handle_endtag(self,tag):
        for node in self.current.ancestors():
            if node.tag==tag and node.parent is not None:self.current=node.parent;break
    def handle_data(self,data):self.current.parts.append(data)


EXCLUDED=re.compile(r'caption|image[_-]?desc|imagedescription|article-relate|inner-article|box[_-]?relat|related|author|credit|signature',re.I)


def body_paragraphs(html,publisher,*,include_description=True):
    if type(include_description) is not bool:
        raise ValueError('include_description must be boolean')
    parser=ArticleParser();parser.feed(html);parser.close()
    def is_root(node):
        if publisher=='vietnamnet.vn':
            return (node.attrs.get('id') in {'ArticleContent','Article-Content'}
                    or (node.attrs.get('id')=='maincontent' and 'maincontent' in node.attrs.get('class','').split()))
        if publisher=='vnexpress.net':return 'fck_detail' in node.attrs.get('class','').split()
        return False
    roots=[n for n in parser.nodes if is_root(n)]
    # A historical mobile wrapper repeats the body id along one ancestor chain.
    # Sibling roots remain ambiguous; select only the innermost nested body.
    innermost=[n for n in roots if all(other in n.ancestors() for other in roots)]
    if len(innermost)!=1:raise ValueError('Unsupported or ambiguous article body layout')
    root=innermost[0];accepted=[];rejected=[]
    for node in parser.nodes:
        if node.tag!='p' or root not in node.ancestors():continue
        ancestors=list(node.ancestors())
        raw_text=node.text();ambiguous_dateline=False
        # VnExpress renders its location stamp separately from the lead text.
        # Concatenating their DOM strings creates words such as "ĐứcTiền".
        # Remove only the observed leading metadata span, never an inline word.
        stamps=[n for n in parser.nodes if n.tag=='span'
                and 'location-stamp' in n.attrs.get('class','').split()
                and node in n.ancestors()]
        if publisher=='vnexpress.net' and stamps:
            parts=[p for p in node.parts if not isinstance(p,str) or p.strip()]
            if ('description' in node.attrs.get('class','').split() and len(stamps)==1
                    and parts and parts[0] is stamps[0] and stamps[0].parent is node):
                rejected.append(' '.join(unicodedata.normalize('NFC',raw_text).split()))
                raw_text=''.join(p if isinstance(p,str) else p.text()
                                 for p in node.parts if p is not stamps[0])
            else:
                ambiguous_dateline=True
        # Only explicit BR marks a logical line; formatting whitespace in HTML
        # is collapsed. FineWeb alignment still requires exact NFC text.
        segments=[' '.join(unicodedata.normalize('NFC',s).split()) for s in raw_text.split('\u2029')]
        segments=[s for s in segments if s]
        if not segments:continue
        bad=any(n.tag in {'table','figure','figcaption','aside','nav','script','style','h1','h2','h3','h4','h5','h6'}
                or EXCLUDED.search(n.attrs.get('class','')+' '+n.attrs.get('id',''))
                or 'box_quangcao' in n.attrs.get('class','').split()
                for n in ancestors[:ancestors.index(root)])
        if any('image' in n.attrs.get('class','').lower().split() for n in ancestors[:ancestors.index(root)]):bad=True
        # The opinion layout embeds the contributor's biography inside the
        # article root; its p.description is not the article's opening lead.
        if publisher=='vnexpress.net' and any(
                'info-detail-tg' in n.attrs.get('class','').split()
                and n.attrs.get('data-campaign')=='Box-TacGia'
                for n in ancestors[:ancestors.index(root)]):bad=True
        if re.search(r'text-align\s*:\s*right',node.attrs.get('style',''),re.I):bad=True
        if node.attrs.get('align','').lower()=='right':bad=True
        if any(n.tag=='img' and node in n.ancestors() for n in parser.nodes):bad=True
        if ambiguous_dateline:bad=True
        if not include_description and 'description' in node.attrs.get('class','').split():bad=True
        (rejected if bad else accepted).extend(segments)
    return accepted,rejected


def extract_html_aligned(raw_text,html,publisher,*,keep_short=True):
    """Align original paragraphs; optionally use the historical length filter.

    ``keep_short=False`` is a data ablation, with identical HTML verification
    and rejection barriers. It does not join text across a rejected paragraph.
    """
    if type(keep_short) is not bool:raise ValueError('keep_short must be boolean')
    source=normalize_source(raw_text);digest=hashlib.sha256(source.encode()).hexdigest()
    accepted,rejected=body_paragraphs(html,publisher)
    counts=collections.Counter(accepted)
    # Ambiguous repeated text is excluded, including a caption repeated in body.
    allowed={p for p,n in counts.items() if n==1 and p not in set(rejected) and '\n' not in p}
    positions={p:i for i,p in enumerate(accepted) if p in allowed}
    matched=[positions[p] for p in source.split('\n') if p in allowed]
    if matched!=sorted(set(matched)):raise ValueError('Source/body paragraph order is ambiguous')
    if PROMOTION.search(source):return [],{'promotional_article':1},digest
    def reject(line):
        if line not in allowed:return 'not_verified_body_paragraph'
        if CAPTION.search(line) or CONTACT.search(line):return 'caption_or_contact'
        if dense_spacing_errors(line):return 'dense_spacing_errors'
        if line.count('“')!=line.count('”') or line.count('"')%2:return 'incomplete_double_quote'
        return None
    windows,reasons,_=prose_windows(source,
        paragraph_rejection=news_line_rejection if keep_short else line_rejection,
        extra_rejection=reject)
    reasons.update(html_body_paragraphs=len(accepted),matched_source_paragraphs=len(matched),html_excluded_paragraphs=len(rejected))
    return windows,reasons,digest

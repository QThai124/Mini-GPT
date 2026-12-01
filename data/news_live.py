"""Validate live publisher evidence separately from historical crawl captures.

Live HTML may only identify original FineWeb paragraphs. It does not replace
the pinned training text or prove that the historical page was identical.
"""
import datetime
import hashlib
import re
from urllib.parse import urlsplit
from data.fineweb_news import article_identity,source_eligible
from data.news_html import ArticleParser


def publisher_article_key(url):
    identity=article_identity(url)
    if not identity or identity['publisher'] not in {'vietnamnet.vn','vnexpress.net'}:
        raise ValueError('Unsupported original publisher article')
    match=re.search(r'-(\d+)\.html$',urlsplit(url).path)
    if not match:raise ValueError('Missing publisher article ID')
    return identity['publisher'],match[1]


def verify_live_capture(body,metadata,expected,max_bytes=4_000_000):
    if not source_eligible(expected):raise ValueError('Out-of-scope pinned source')
    if not 0<len(body)<=max_bytes:raise ValueError('Invalid publisher response size')
    if metadata.get('status')!=200:raise ValueError('Publisher response is not HTTP 200')
    digest=hashlib.sha256(body).hexdigest()
    if metadata.get('sha256')!=digest:raise ValueError('Publisher response digest mismatch')
    final=metadata.get('final_url','')
    if urlsplit(final).scheme!='https' or publisher_article_key(final)!=publisher_article_key(expected['url']):
        raise ValueError('Publisher article identity mismatch')
    timestamp=datetime.datetime.fromisoformat(metadata['timestamp'])
    if timestamp.tzinfo is None:raise ValueError('Missing capture timezone')
    headers={k.lower():v for k,v in metadata['headers'].items()}
    if headers.get('content-type','').split(';',1)[0].strip().lower() not in {'text/html','application/xhtml+xml'}:
        raise ValueError('Publisher response is not HTML')
    page=body.decode(metadata.get('encoding') or 'utf-8',errors='strict')
    parser=ArticleParser();parser.feed(page);parser.close()
    canonicals=[n.attrs.get('href','') for n in parser.nodes if n.tag=='link' and 'canonical' in n.attrs.get('rel','').lower().split()]
    if len(canonicals)!=1 or publisher_article_key(canonicals[0])!=publisher_article_key(expected['url']):
        raise ValueError('Publisher canonical article mismatch')
    return page,dict(method='live_original_publisher',body_sha256=digest,final_url=final,
                     canonical_url=canonicals[0],timestamp=metadata['timestamp'],article_identity_verified=True,
                     historical_capture_verified=False)

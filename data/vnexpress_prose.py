"""Source-specific prose extraction for a pinned, article-addressed news corpus."""
import hashlib
import re
from urllib.parse import urlsplit
from data.wiki_prose import normalize_source, prose_windows
from data.prose_spacing import dense_spacing_errors

REPOSITORY='tmnam20/Vietnamese-News'
REVISION='a5a26c8bf7c36ccb0870e9bb94474c021fcfd757'
SUBSET='vnexpress'
SOURCE_SPEC=dict(repository=REPOSITORY,revision=REVISION,subset=SUBSET)
CAPTION=re.compile(r'(?:^|\s)(?:Ảnh|Video|Đồ họa|Nguồn):',re.I)
PROMOTION=re.compile(r'\b(?:hotline|đặt mua|mua ngay|khuyến mãi|khuyến mại|ưu đãi|bảo hành|liên hệ tư vấn)\b',re.I)


def canonical_article_url(value):
    try:
        url=urlsplit(value)
        if (url.scheme!='https' or url.hostname!='vnexpress.net' or url.username is not None
                or url.password is not None or url.port is not None or url.query or url.fragment
                or not re.fullmatch(r'/[^/]+-\d+\.html',url.path)):
            return None
        return 'https://vnexpress.net'+url.path
    except (TypeError,ValueError):
        return None


def source_eligible(row):
    return (row.get('source')==REPOSITORY and row.get('source_revision')==REVISION
            and row.get('source_subset')==SUBSET and canonical_article_url(row.get('url')) is not None
            and isinstance(row.get('title'),str) and bool(row['title'].strip()))


def extract_article(content):
    """Keep source spans and never repair/rewrite lexical material."""
    if not isinstance(content,str):return [],{'missing_content':1},None
    text=normalize_source(content)
    if PROMOTION.search(text):
        return [],{'promotional_article':1},hashlib.sha256(text.encode()).hexdigest()
    def reject(line):
        if CAPTION.search(line):return 'caption_or_credit'
        if dense_spacing_errors(line):return 'dense_spacing_errors'
        return None
    windows,counts,digest=prose_windows(content,extra_rejection=reject)
    if sum(len(w['text']) for w in windows)<600:
        counts['insufficient_article_prose']=1
        return [],counts,digest
    return windows,counts,digest

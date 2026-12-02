"""Pinned news-only source identities and an opt-in short-paragraph study.

These functions do not admit a corpus to training. Grouped decontamination,
source audits and reviewed manifests remain separate requirements.
"""
import hashlib
import re
from urllib.parse import urlsplit, unquote
from data.wiki_prose import line_rejection, normalize_source, prose_windows
from data.dantri_prose import CAPTION, CONTACT, TAIL, PROMOTION
from data.prose_spacing import dense_spacing_errors

REPOSITORY='HuggingFaceFW/fineweb-2'
REVISION='af9c13333eb981300149d5ca60a8e9d659b276b9'
RAW_FILES={'data/vie_Latn/train/000_00000.parquet':'337df3c387a7d5bc854059605acb9382e3887dc7ab0da958ecfe3f73d6219acf'}
SOURCE_SPEC=dict(repository=REPOSITORY,revision=REVISION,config='vie_Latn',split='train',files=RAW_FILES)
HOSTS={host:'vnexpress.net' for host in ['vnexpress.net','doisong.vnexpress.net','giadinh.vnexpress.net','giaitri.vnexpress.net','dulich.vnexpress.net']}
HOSTS.update({h:h for h in ['dantri.com.vn','tuoitre.vn','thanhnien.vn','vietnamnet.vn','vtc.vn']})
HOSTS.update({'m.vietnamnet.vn':'vietnamnet.vn','m.thanhnien.vn':'thanhnien.vn'})
PATTERNS={
 'vnexpress.net':r'/(?:[^/]+/)*[^/]+-\d+\.html',
 'dantri.com.vn':r'/[^/]+/[^/]+-\d+\.htm',
 'tuoitre.vn':r'/(?:[^/]+-\d+\.htm|(?:[^/]+/)*\d+/[^/]+\.html|(?:[^/]+/)+\d+\.html)',
 'thanhnien.vn':r'/(?:[^/]+/)*[^/]+-(?:post)?\d+\.html',
 'vietnamnet.vn':r'/(?:vn/(?:[^/]+/)*\d+/[^/]+\.html|(?:vn/(?:[^/]+/)*)?[^/]+-\d+\.html)',
 'vtc.vn':r'/(?:[^/]+-ar\d+\.html|\d+-\d+/[^/]+/[^/]+\.htm)'}
NON_PROSE_PATH=re.compile(r'/(?:photo|video|infographics|interactive|tag|tags|chu-de|tim-kiem|search)(?:/|$)',re.I)
CREDIT=re.compile(r'^(?:theo\s|nguồn\s*:|ảnh\s*:|video\s*:|tác giả\s*:|biên tập\s*:|đọc thêm\b|xem thêm\b)',re.I)


def article_identity(value):
    try:
        u=urlsplit(value)
        host=(u.hostname or '').removeprefix('www.')
        publisher=HOSTS.get(host)
        if (not publisher or u.scheme not in {'http','https'} or u.username is not None
                or u.password is not None or u.port is not None or u.query or u.fragment):
            return None
        decoded=unquote(u.path)
        if any(p in {'.','..'} for p in decoded.split('/')) or '\\' in decoded or any(ord(c)<32 for c in decoded):
            return None
        if (NON_PROSE_PATH.search(decoded) or re.search(r'/(?:tag|topic)-\d+(?:-\d+)?\.html$',decoded,re.I)
                or not re.fullmatch(PATTERNS[publisher],u.path)):
            return None
        # Mobile aliases share identity; editorial subdomains keep their identity.
        canonical_host=publisher if host.startswith('m.') else host
        return dict(publisher=publisher,canonical_url='https://'+canonical_host+u.path)
    except (TypeError,ValueError):
        return None


def source_eligible(row):
    return (row.get('source')==REPOSITORY and row.get('source_revision')==REVISION
            and row.get('source_config')=='vie_Latn' and row.get('source_split')=='train'
            and row.get('source_file') in RAW_FILES
            and row.get('source_file_sha256')==RAW_FILES[row['source_file']]
            and row.get('language')=='vie' and row.get('language_script')=='Latn'
            and isinstance(row.get('language_score'),(int,float)) and row['language_score']>=.9
            and article_identity(row.get('url')) is not None)


def news_line_rejection(line):
    """Relax length only for short, complete prose; headings/credits stay out."""
    if len(line)>=100:return line_rejection(line)
    if CREDIT.search(line):return 'credit_or_navigation'
    reason=line_rejection(line,min_chars=12,min_words=4)
    if reason:return reason
    words=re.findall(r'[^\W\d_]+',line,flags=re.UNICODE)
    if words and all(w[0].isupper() for w in words):return 'name_or_title_line'
    return None


def extract_article(content, *, keep_short=False):
    """Exact normalized-source windows; short-line treatment is opt-in."""
    if not isinstance(content,str):raise ValueError('Source content must be text')
    source=normalize_source(content)
    digest=hashlib.sha256(source.encode()).hexdigest()
    if PROMOTION.search(source):return [],{'promotional_article':1},digest
    end=len(source);offset=0
    for line in source.split('\n'):
        if TAIL.search(line):end=offset;break
        offset+=len(line)+1
    def reject(line):
        if CAPTION.search(line):return 'caption_or_credit'
        if CONTACT.search(line):return 'contact_or_link'
        if dense_spacing_errors(line):return 'dense_spacing_errors'
        if line.count('“')!=line.count('”') or line.count('"')%2:return 'incomplete_double_quote'
        return None
    windows,counts,_=prose_windows(source[:end],extra_rejection=reject,
                         paragraph_rejection=news_line_rejection if keep_short else line_rejection)
    if end<len(source):counts['terminal_service_block']=1
    return windows,counts,digest

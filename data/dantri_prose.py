"""Source-aligned prose from the pinned Dan Tri news subset.

These are extraction checks, not a factual or semantic quality certificate.
Rejected paragraphs are barriers; text on either side is never stitched.
"""
import hashlib
import re
from urllib.parse import urlsplit

from data.prose_spacing import dense_spacing_errors
from data.wiki_prose import normalize_source, prose_windows

REPOSITORY = 'tmnam20/Vietnamese-News'
REVISION = 'a5a26c8bf7c36ccb0870e9bb94474c021fcfd757'
SOURCE_SPEC = dict(repository=REPOSITORY, revision=REVISION, subset='dantri')
CATEGORIES = frozenset({'doi-song', 'nhip-song-tre', 'tam-long-nhan-ai',
                        'giao-duc', 'du-lich', 'xa-hoi'})
CAPTION = re.compile(r'(?:\b(?:ảnh|video|clip|nguồn|đồ họa)\s*:|ảnh cắt từ|ảnh minh họa|chụp màn hình)', re.I)
PROMOTION = re.compile(r'\b(?:hotline|đặt mua|mua ngay|khuyến mãi|khuyến mại|ưu đãi|liên hệ tư vấn|đặt phòng ngay|giảm giá độc quyền)\b', re.I)
TAIL = re.compile(r'^(?:mọi sự giúp đỡ|bạn đọc (?:ủng hộ|hỗ trợ)|thông tin (?:liên hệ|đặt phòng)|liên hệ (?:đặt|tư vấn)|theo dõi .* trên|đọc thêm|xem thêm)\b', re.I)
CONTACT = re.compile(r'https?://|www\.|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b(?:số tài khoản|số điện thoại|swift code|account number)\b', re.I)


def canonical_article_url(value):
    try:
        u = urlsplit(value)
        if (u.scheme != 'https' or u.hostname not in {'dantri.com.vn', 'www.dantri.com.vn'}
                or u.username is not None or u.password is not None or u.port is not None
                or u.query or u.fragment
                or not re.fullmatch(r'/[a-z0-9-]+/[^/]+-\d+\.htm', u.path)):
            return None
        return 'https://dantri.com.vn' + u.path
    except (TypeError, ValueError):
        return None


def source_eligible(row):
    url = canonical_article_url(row.get('url'))
    return (row.get('source') == REPOSITORY and row.get('source_revision') == REVISION
            and row.get('source_subset') == 'dantri' and url is not None
            and url.split('/')[3] in CATEGORIES
            and isinstance(row.get('title'), str) and bool(row['title'].strip()))


def extract_article(content, title=''):
    if not isinstance(content, str):
        return [], {'missing_content': 1}, None
    source = normalize_source(content)
    digest = hashlib.sha256(source.encode()).hexdigest()
    if PROMOTION.search(source + '\n' + normalize_source(title)):
        return [], {'promotional_article': 1}, digest
    if re.search(r'tử vi|cung hoàng đạo|12 con giáp|trúng thưởng', title, re.I):
        return [], {'outside_prose_focus': 1}, digest
    # Truncate only at a visible terminal service block; original offsets survive.
    end = len(source)
    offset = 0
    for line in source.split('\n'):
        if TAIL.search(line):
            end = offset
            break
        offset += len(line) + 1

    def reject(line):
        if CAPTION.search(line):
            return 'caption_or_credit'
        if CONTACT.search(line):
            return 'contact_or_link'
        if dense_spacing_errors(line):
            return 'dense_spacing_errors'
        if line.count('“') != line.count('”') or line.count('"') % 2:
            return 'incomplete_double_quote'
        return None

    windows, counts, _ = prose_windows(source[:end], extra_rejection=reject)
    if end < len(source):
        counts['terminal_service_block'] = 1
    if sum(len(w['text']) for w in windows) < 600:
        counts['insufficient_article_prose'] = 1
        windows = []
    return windows, counts, digest

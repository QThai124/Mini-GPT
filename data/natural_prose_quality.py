"""Conservative, inspectable filters for a Vietnamese prose recovery corpus.

These heuristics select candidates for reading; they do not certify semantics.
No model evaluation prompt or reference completion is used to score a document.
"""
from collections import Counter
import html
import re
import unicodedata
from urllib.parse import urlsplit

BAD_TOPIC = re.compile(
    r'\b(?:hotline|khuyến mãi|khuyến mại|mua ngay|đặt hàng|giá bán|nhà cái|casino|'
    r'lô đề|chăn gối|quan hệ tình dục|liều dùng|ung thư|thuốc kháng sinh|'
    r'nghị định|thông tư|quyết định số)\b', re.I)
CONTACT = re.compile(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|\b(?:0[35789])(?:[ .-]?\d){8}\b')
BOILERPLATE = re.compile(r'đăng nhập|đăng ký thành viên|bạn chưa có tài khoản|'
                         r'vui lòng đăng nhập|bài viết liên quan|thành viên mới|'
                         r'các bạn tải về|xem ngay nhé|đại lý phân phối', re.I)
MARKETING = re.compile(r'\b(?:bảo hành|thương hiệu|chính hãng|giá rẻ|sản phẩm|'
                       r'khách hàng|cung cấp|mang đến|liên hệ|địa chỉ uy tín)\b', re.I)
TECHNICAL = re.compile(r'\b(?:gia công|thông số|phần mềm|cấu hình|module|'
                       r'công cụ|điện thoại|smartphone)\b', re.I)
PRONOUN = re.compile(r'\b(?:tôi|chúng tôi|em|mẹ|bố|cha|bà|ông|cậu bé|cô bé|đứa trẻ)\b', re.I)
NARRATIVE = re.compile(r'\b(?:hôm ấy|hôm đó|hôm nay|buổi sáng|buổi chiều|buổi tối|'
                       r'hồi nhỏ|tuổi thơ|ngày xưa|một hôm|nhớ|cười|khóc|nhìn|nghe|'
                       r'đi về|trở về|sáng hôm sau|căn nhà|đến trường)\b', re.I)
EXPLAIN = re.compile(r'\b(?:chúng ta|bạn có thể|bạn nên|giúp|bởi vì|vì vậy|'
                     r'cần phải|trước khi|sau khi|để có|học cách|thói quen)\b', re.I)
FUNCTION = {'và', 'là', 'của', 'có', 'một', 'những', 'được', 'không', 'trong',
            'với', 'đã', 'cho', 'khi', 'đến', 'thì', 'để', 'này', 'người', 'cũng'}
# A bounded source cohort after unrestricted web samples exposed machine
# translations, sales pages and low-quality forum spelling. Every retained
# passage still passes the text filters and the corpus reading audit.
EDITORIAL_DOMAINS = {
    'vnexpress.net', 'dantri.com.vn', 'tuoitre.vn', 'thanhnien.vn', 'vietnamnet.vn',
    'laodong.vn', 'nld.com.vn', 'plo.vn', 'nhandan.vn', 'vov.vn', 'vtv.vn',
    'tienphong.vn', 'giaoducthoidai.vn', 'baovanhoa.vn', 'phunuonline.com.vn',
    'phunuvietnam.vn', 'giadinh.net.vn', 'baophunuthudo.vn', 'hanoimoi.com.vn',
    'baotintuc.vn', 'nongnghiep.vn', 'qdnd.vn', 'sggp.org.vn', 'baodongnai.com.vn',
    'vanvn.vn', 'vanhocsaigon.com', 'vanhocquenha.vn', 'tapchisonghuong.com.vn',
    'baoquangnam.vn', 'baothuathienhue.vn', 'baobinhdinh.vn', 'baocantho.com.vn',
    'baokhanhhoa.vn', 'baonghean.vn', 'vndoc.com', 'vietjack.com', 'loigiaihay.com',
    'download.vn', 'hoc247.net', 'doctailieu.com', 'thuthuat.taimienphi.vn',
}


def editorial_domain(host):
    matches = [d for d in EDITORIAL_DOMAINS if host == d or host.endswith('.' + d)]
    return max(matches, key=len) if matches else None


def normalize_prose(text):
    text = unicodedata.normalize('NFC', html.unescape(text))
    text = text.replace('\ufeff', '').replace('\u200b', '').replace('\xad', '')
    return '\n'.join(re.sub(r'[\t \xa0]+', ' ', line).strip()
                     for line in text.replace('\r\n', '\n').split('\n')).strip()


def inspect_prose(record):
    text = normalize_prose(record['text'])
    words = re.findall(r'[^\W\d_]+', text.lower())
    host = (urlsplit(record.get('url', '')).hostname or '').lower().removeprefix('www.')
    evidence = {'words': len(words), 'host': host}
    def reject(reason): return {'accepted': False, 'reason': reason, **evidence}
    if not host: return reject('missing_source_host')
    domain = editorial_domain(host)
    if domain is None: return reject('outside_reviewed_source_cohort')
    evidence['source_group'] = domain
    if not 120 <= len(words) <= 3500: return reject('length')
    if record.get('language') != 'vie' or record.get('language_score', 0) < .9:
        return reject('language')
    if '\ufffd' in text or any(ord(c) < 32 and c not in '\n\t' for c in text):
        return reject('encoding')
    letters = [c for c in text if c.isalpha()]
    if sum(c.isdigit() for c in text) / len(text) > .015: return reject('numeric_heavy')
    if sum(c in 'ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ' for c in text.lower()) / max(1, len(letters)) < .06:
        return reject('weak_vietnamese_orthography')
    if sum(w in FUNCTION for w in words) / len(words) < .08: return reject('weak_prose')
    if len(re.findall(r'[.!?](?:["”’»]?)(?:\s|$)', text)) < 4: return reject('few_sentences')
    if BAD_TOPIC.search(text): return reject('outside_basic_prose_scope')
    if len(MARKETING.findall(text)) >= 4: return reject('marketing_density')
    if len(TECHNICAL.findall(text)) >= 6: return reject('technical_density')
    if CONTACT.search(text): return reject('contact_details')
    if BOILERPLATE.search(text): return reject('site_or_forum_boilerplate')
    if len(re.findall(r'https?://|www\.', text)) > 1: return reject('links')
    if text.count('|') > 4 or len(re.findall(r'<[^>]+>|\{\{|\}\}', text)) > 2:
        return reject('markup')
    lines = [line for line in text.splitlines() if len(line) >= 30]
    if not lines: return reject('no_body')
    counts = Counter(lines)
    if sum((n - 1) * len(line) for line, n in counts.items()) / len(text) > .1:
        return reject('repeated_paragraphs')
    p, n, e = len(PRONOUN.findall(text)), len(NARRATIVE.findall(text)), len(EXPLAIN.findall(text))
    evidence.update(pronouns=p, narrative_markers=n, explanatory_markers=e)
    if p >= 5 and n >= 3: kind = 'narrative'
    elif e >= 4: kind = 'explanatory'
    else: return reject('not_narrative_or_explanatory')
    return {'accepted': True, 'kind': kind, 'text': text, **evidence}

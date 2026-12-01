"""Conservative source and surface checks for a native Vietnamese news subset.

These checks reject observable extraction defects; they do not certify facts or
semantic quality. Retained windows must be exact slices of normalized articles.
"""
import re
import unicodedata
from urllib.parse import urlsplit

REPOSITORY = 'VLUS06/VietOnlineNews'
REVISION = 'bd8d2a865c8981d34cb9d85f69f62bda7c40b520'
CATEGORIES = frozenset({'Đời sống', 'Giáo dục', 'Du lịch'})
SUPPORTED_CATEGORIES = CATEGORIES | frozenset({
    'Giải trí', 'Kinh doanh', 'Thời sự', 'Thể thao', 'Khoa học công nghệ',
    'Xe', 'Thế giới', 'Sức khỏe', 'Pháp luật', 'Bất động sản',
})
PUBLISHERS = {'Thanh Niên': 'thanhnien.vn', 'Tuổi Trẻ': 'tuoitre.vn'}
TONES = frozenset('\u0300\u0301\u0303\u0309\u0323')
STOCK = re.compile(r'\b(?:freepik|envato|pixabay|unsplash|shutterstock|istock)\b', re.I)
CAPTION = re.compile(r'\b(?:NVCC|TTO|TTXVN)\b|\bảnh\s*:|gia đình cung cấp|chụp màn hình|xem (?:thêm|video|nhanh)|click vào', re.I)
PHONE = re.compile(r'(?<!\d)(?:\+?84|0)\d(?:[.\s-]?\d){7,10}(?!\d)')


def normalize_article(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def news_source_eligible(row, *, categories=CATEGORIES):
    # Broader studies must declare their category subset in their own manifest.
    # The historical default remains the original three-topic subset.
    if not isinstance(categories, (set, frozenset, list, tuple)):
        return False
    if not categories or any(c not in SUPPORTED_CATEGORIES for c in categories):
        return False
    metadata = row.get('metadata', {})
    if not isinstance(metadata, dict):return False
    try:url = urlsplit(metadata.get('url', ''))
    except (ValueError, TypeError):return False
    return (row.get('source') == REPOSITORY and row.get('source_revision') == REVISION
            and metadata.get('category') in categories
            and metadata.get('publisher') in PUBLISHERS
            and url.scheme == 'https' and url.hostname == PUBLISHERS[metadata['publisher']]
            and not url.username and not url.password and bool(url.path.strip('/')))


def reject_article(title, text):
    if not 500 <= len(text) <= 30000:return 'article_length'
    if re.search(r'xổ số|trúng số|trúng thưởng|giải độc đắc', title+' '+text, re.I):return 'lottery'
    if re.search(r'tử vi|cung hoàng đạo|12 con giáp',title,re.I):return 'horoscope'
    if re.search(r'ưu đãi|khuyến mãi|siêu hời|giảm giá|mua ngay', title, re.I):return 'promotion'
    if STOCK.search(text):return 'stock_photo_listicle'
    if re.search(r'<[^>]+>|javascript:|\ufffd', text):return 'markup_or_encoding'
    return None


def reject_window(text):
    words = re.findall(r'[^\W\d_]+', text)
    if len(text) < 200 or len(words) < 35:return 'short'
    # A leftover separator can survive removal of an inline link or heading.
    # Exclude the ambiguous source slice; never silently strip and repair it.
    if re.match(r'''^[\s"“‘'«]*[.,;:!?…]''', text):return 'leading_orphan_punctuation'
    if words[0][0].islower():return 'incomplete_start'
    if not re.search(r'[.!?]["”’\']?$', text):return 'incomplete_end'
    if CAPTION.search(text):return 'caption_or_navigation'
    if any(len(a)>1 and len(b)>1 and a.isupper() and b.isupper()
           for a,b in zip(words,words[1:])):return 'uppercase_credit'
    if re.search(r'https?://|www\.|[\w.+-]+@[\w.-]+\.[a-z]{2,}',text,re.I) or PHONE.search(text):return 'contact_or_link'
    if any(a.islower() and b.isupper() for word in words for a,b in zip(word,word[1:])):return 'merged_case'
    if any(m.group(1)[0].islower() for m in re.finditer(r'\b[A-ZĐ]\s+([^\W\d_]{2,})\b',text)):return 'broken_initial'
    if any(sum(c in TONES for c in unicodedata.normalize('NFD',word))>1 for word in words):return 'merged_or_multitone_word'
    if any(re.match(r'^[A-Za-z]{6,}[^\x00-\x7f]',word) for word in words):return 'merged_foreign_word'
    if re.search(r'\d[^\W\d_]|[,;:!?][^\W\d_]',text):return 'missing_separator'
    if sum(c.isdigit() for c in text)/len(text)>.045:return 'numeric_table'
    if len(re.findall(r'(?:^|\s)\d+[.)]',text))>=3:return 'numbered_list'
    low=[w.casefold() for w in words]
    grams=[tuple(low[i:i+8]) for i in range(len(low)-7)]
    if grams and 1-len(set(grams))/len(grams)>.08:return 'repetition'
    return None


def source_segments(raw_text, author=''):
    """Keep contiguous raw line ranges separated by headings/credits/captions.

    Inline links often split a sentence over several raw lines. They remain
    adjacent; a removed line creates a barrier and is never stitched around.
    Returned offsets refer to NFC/whitespace-normalized *complete* source text.
    """
    lines=[normalize_article(line) for line in raw_text.splitlines()]
    lines=[line for line in lines if line]
    if len(lines)<2:return []  # Flat exports have no reliable structural evidence.
    offsets=[];offset=0
    for line in lines:offsets.append(offset);offset+=len(line)+1
    whole=' '.join(lines)
    assert whole==normalize_article(raw_text)
    terminal=lambda s:bool(re.search(r'[.!?]["”’\']?$',s))
    def credit(line,following):
        if len(line)>120:return False
        if re.match(r'(?i)^(?:ảnh|photo|nguồn|video|đồ họa)\s*:',line):return True
        if CAPTION.fullmatch(line) or STOCK.fullmatch(line):return True
        words=re.findall(r'[^\W\d_]+',line)
        if not words or terminal(line):return False
        # Proper nouns may be inline links ("New Zealand\nlà ..."), not credits.
        if following and (following[0].islower() or following[0] in '([,;:'):return False
        if author and line.casefold()==normalize_article(author).casefold():return True
        # Standalone personal names and uppercase credit lines are excluded.
        return ((len(words)>=2 and all(w.isupper() for w in words))
                or (2<=len(words)<=5 and all(w[0].isupper() and w[1:].islower() for w in words)
                    and len(' '.join(words))==len(line)))
    blocked=set()
    for i,line in enumerate(lines):
        if credit(line,lines[i+1] if i+1<len(lines) else ''):
            blocked.add(i)
            # Also exclude the preceding caption, including its inline fragments.
            j=i-1
            if j>=0:
                blocked.add(j);j-=1
                while j>=0 and not terminal(lines[j]):blocked.add(j);j-=1
        elif len(line)<=150 and not terminal(line) and i+1<len(lines):
            starts_after_sentence=i==0 or terminal(lines[i-1])
            next_is_sentence=lines[i+1][0].isupper() or lines[i+1][0] in '"“'
            if starts_after_sentence and next_is_sentence:blocked.add(i)
    segments=[];start=None
    for i,line in enumerate(lines):
        if i in blocked:
            if start is not None:
                end=offsets[i]-1
                if end>start:segments.append((start,end,whole[start:end]))
                start=None
        elif start is None:start=offsets[i]
    if start is not None:segments.append((start,len(whole),whole[start:]))
    return segments


def complete_raw_paragraphs(raw_text):
    """Use complete individual raw lines, avoiding uncertain link/credit joins.

    Long lines can yield contiguous sentence windows. Short inline fragments,
    headings and captions are rejected by the normal window checks.
    """
    lines=[normalize_article(line) for line in raw_text.splitlines()]
    lines=[line for line in lines if line]
    whole=' '.join(lines)
    assert whole==normalize_article(raw_text)
    offset=0
    for line_index,line in enumerate(lines):
        for start,end,text in contiguous_windows(line):
            if reject_window(text) is None:
                yield offset+start,offset+end,text,line_index
        offset+=len(line)+1


def contiguous_windows(text, preferred=850, maximum=1300):
    """Nonoverlapping sentence-ended slices; never concatenate across a reject."""
    start=0
    ends=[m.end() for m in re.finditer(r'[.!?]["”’\']?(?=\s|$)',text)]
    for end in ends:
        if end-start < preferred:continue
        if end-start<=maximum:
            yield start,end,text[start:end]
            start=end
            while start<len(text) and text[start].isspace():start+=1
        else:
            earlier=[e for e in ends if start+200<=e<=start+maximum]
            if earlier:
                cut=earlier[-1];yield start,cut,text[start:cut];start=cut
                while start<len(text) and text[start].isspace():start+=1
            # A long unbroken extraction is rejected, not split mid-word.
            if end-start>maximum:
                start=end
                while start<len(text) and text[start].isspace():start+=1
    if start<len(text) and 200<=len(text)-start<=maximum:yield start,len(text),text[start:]

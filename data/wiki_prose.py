"""Conservative, source-aligned prose windows from the pinned Vietnamese Wiki.

Filtering is structural, not a claim of factual or translation correctness.
Rejected lines are hard boundaries: text on either side is never joined.
"""
import hashlib
import re
import unicodedata
from urllib.parse import urlsplit

REPOSITORY = 'wikimedia/wikipedia'
REVISION = '859a94672c6c0a0cfd1c19c5506d02e0e4604cda'
CONFIG = '20231101.vi'
SOURCE_SPEC = dict(repository=REPOSITORY, revision=REVISION, config=CONFIG)
END_SECTIONS = {'tham khảo', 'chú thích', 'ghi chú', 'liên kết ngoài', 'xem thêm',
                'tài liệu tham khảo', 'nguồn tham khảo', 'đọc thêm', 'tham chiếu'}
VI_LETTERS = set('ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ')
SENTENCE_END = re.compile(r'[.!?][\"”’\')\]]*(?:\s|$)')
BAD_MARKUP = re.compile(r'https?://|www\.|\[|\]|\{|\}|<|>|\||\ufffd', re.I)
EMPTY_PUNCTUATION = re.compile(r'\(\s*[;,)]|[;,]\s*[;,]|[;,]\s*\)')


def normalize_source(text):
    """NFC and horizontal spaces only; retain every line as a boundary."""
    return '\n'.join(' '.join(unicodedata.normalize('NFC', line).split())
                     for line in text.splitlines())


def source_eligible(row):
    try:
        url = urlsplit(row['url'])
        return (row.get('source') == REPOSITORY
                and row.get('source_revision') == REVISION
                and row.get('source_config') == CONFIG
                and url.scheme == 'https' and url.hostname == 'vi.wikipedia.org'
                and url.username is None and url.password is None
                and url.port is None and url.path.startswith('/wiki/')
                and len(url.path) > len('/wiki/') and not url.query and not url.fragment
                and str(row.get('article_id', '')).isdigit()
                and isinstance(row.get('title'), str) and bool(row['title'].strip()))
    except (KeyError, TypeError, ValueError):
        return False


def line_rejection(line, *, min_chars=100, min_words=22):
    if len(line) < min_chars:
        return 'short_or_heading'
    if len(line) > 3200:
        return 'overlong_paragraph'
    if BAD_MARKUP.search(line) or EMPTY_PUNCTUATION.search(line):
        return 'residual_markup'
    opening = line.lstrip('\"“\'‘(')
    if not opening or not opening[0].isupper():
        return 'incomplete_opening'
    if not re.search(r'[.!?][\"”’\')]*$', line):
        return 'incomplete_ending'
    if any(line.count(a) != line.count(b) for a, b in [('(', ')')]):
        return 'unbalanced_parenthesis'
    if sum(c.isalpha() for c in line) / len(line) < .65:
        return 'low_letter_fraction'
    if sum(c.isdigit() for c in line) / len(line) > .06:
        return 'high_digit_fraction'
    if sum(c in VI_LETTERS for c in line.lower()) / len(line) < .025:
        return 'low_vietnamese_diacritics'
    if len(line.split()) < min_words or not SENTENCE_END.search(line):
        return 'not_prose'
    words = line.casefold().split()
    grams = [tuple(words[i:i+5]) for i in range(len(words)-4)]
    if grams and 1-len(set(grams))/len(grams) > .12:
        return 'repeated_phrase'
    return None


def prose_windows(raw_text, *, min_chars=350, max_chars=3200, extra_rejection=None,
                  paragraph_rejection=line_rejection):
    """Return exact spans in normalized source, plus transparent reject counts."""
    if not 100 <= min_chars <= max_chars <= 3200:
        raise ValueError('Invalid prose window limits')
    source = normalize_source(raw_text)
    rows, counts, pending = [], {}, []

    def flush():
        if pending:
            start, end = pending[0][0], pending[-1][1]
            text = source[start:end]
            if len(text) >= min_chars and len(SENTENCE_END.findall(text)) >= 2:
                rows.append(dict(text=text, source_span=[start, end],
                                 paragraph_spans=[list(span) for span in pending]))
            else:
                counts['short_run'] = counts.get('short_run', 0)+1
            pending.clear()

    offset = 0
    for line in source.split('\n'):
        start, end = offset, offset+len(line)
        offset = end+1
        if not line:
            continue
        if line.casefold().rstrip(' :') in END_SECTIONS:
            flush()
            counts['reference_tail'] = counts.get('reference_tail', 0)+1
            break
        reason = paragraph_rejection(line)
        if reason is None and extra_rejection is not None:
            reason = extra_rejection(line)
        if reason:
            flush()
            counts[reason] = counts.get(reason, 0)+1
            continue
        if pending and end-pending[0][0] > max_chars:
            flush()
        if len(line) <= max_chars:
            pending.append((start, end))
        else:
            counts['overlong_paragraph'] = counts.get('overlong_paragraph', 0)+1
    flush()
    return rows, counts, hashlib.sha256(source.encode()).hexdigest()

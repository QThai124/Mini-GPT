"""Surface checks for expanded prose; these do not certify semantic quality."""
import hashlib
import re
import unicodedata

from data.book_prose import reject_book_window
from data.continuation_quality import normalized

TONE_MARKS = set('\u0300\u0301\u0303\u0309\u0323')


def book_identity(text):
    """Group alternate exports with the same normalized title/author header."""
    header, separator, _ = text.partition('Chào mừng các bạn')
    if not separator or not 4 <= len(header.strip()) <= 240:
        return None
    return hashlib.sha256(normalized(header).encode('utf-8')).hexdigest(), header.strip()


def multiple_tone_words(text):
    # Old exports sometimes turn sentence-final punctuation into another vowel
    # accent: e.g. 'rồị'. Reject, rather than guessing and silently rewriting it.
    return [word for word in re.findall(r'[^\W\d_]+', text, re.UNICODE)
            if sum(c in TONE_MARKS for c in unicodedata.normalize('NFD', word)) > 1]


def reject_expanded_window(text):
    why = reject_book_window(text)
    if why:
        return why
    if multiple_tone_words(text):
        return 'multiple_tone_ocr'
    if re.search(r'<[^>]+>|\b(?:hkkm|converter|javascript)\b', text, re.I):
        return 'export_residue'
    # A stage script is a different distribution from ordinary narrative prose.
    if len(re.findall(r'(?:^|[.!?]\s+)[A-ZÀ-Ỹ][A-ZÀ-Ỹ ]{2,25}:', text)) >= 3:
        return 'stage_script'
    words = normalized(text).split()
    grams = [tuple(words[i:i+8]) for i in range(len(words)-7)]
    if grams and 1 - len(set(grams))/len(grams) > .12:
        return 'repetition'
    return None


def book_split(group_id):
    bucket = int(hashlib.sha256(('expanded-books-split-19210:' + group_id).encode()).hexdigest()[:8], 16) % 100
    return 'expanded_val' if bucket == 0 else 'expanded_test' if bucket == 1 else 'train'

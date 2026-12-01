"""Additional whole-article exclusions identified in the fixed source review.

These checks do not correct text, infer facts or classify narrative quality.
Manual source exclusions belong in the versioned review file, not this module.
"""
import re
from data.dantri_refinement import article_rejection as prior_rejection
from data.wiki_prose import VI_LETTERS

# Restrict to malformed phrases actually read in the training-source review.
# Ordinary reduplication ("từ từ") and adjacent different grammatical uses
# ("tồn tại tại", "để để dành") must remain valid.
EXTRA_DUPLICATE_FUNCTION_WORD = re.compile(
    r'\b(?:để\s+để\s+(?:nuôi|mất|phòng)|với\s+với\s+sự|'
    r'trở\s+nên\s+nên|xuất\s+hiện\s+tại\s+tại)\b', re.I)


def joined_vietnamese_word(text):
    """Find an accented lower/upper word join; leave unaccented brand casing."""
    for match in re.finditer(r'[^\W\d_]+', text, re.UNICODE):
        word = match.group()
        for i in range(1, len(word)-1):
            if (word[i-1].islower() and word[i].isupper() and word[i+1].islower()
                    and any(c in VI_LETTERS for c in word[:i].casefold())):
                return word
    return None


def article_rejection(title, windows):
    reason = prior_rejection(title, windows)
    if reason:
        return reason
    text = '\n'.join(w['text'] for w in windows)
    if joined_vietnamese_word(title+'\n'+text):
        return 'joined_accented_words'
    if EXTRA_DUPLICATE_FUNCTION_WORD.search(text):
        return 'additional_repeated_function_word'
    lower = (title+'\n'+text).casefold()
    if ('thương hiệu' in lower and 'tài trợ' in lower
            and ('fanpage' in lower or 'phủ sóng mạnh mẽ' in lower)):
        return 'sponsored_program_promotion'
    return None

"""Transparent lexical scores; these are not a factuality judge."""

from collections import Counter
import re
import unicodedata


def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold(), flags=re.UNICODE)


def lexical_scores(prediction, reference):
    p, r = words(prediction), words(reference)
    common = sum((Counter(p) & Counter(r)).values())
    f1 = 2 * common / (len(p) + len(r)) if p or r else 1.0
    trigrams = [tuple(p[i : i + 3]) for i in range(max(0, len(p) - 2))]
    return {
        'exact_match': float(p == r),
        'token_f1': f1,
        'word_trigram_repeat': 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0,
        'replacement_characters': prediction.count('\ufffd'),
    }


LEADING = {'m\u1ed9t', 'nh\u1eefng', 'c\u00e1c', 'lo\u1ea1i', 'd\u1ea1ng', 'ki\u1ec3u'}


# A ' l\u00e0 ' that only introduces another name ('thường gọi là', 'húy là', 'tên thật là') is skipped.
ALIAS_LAST = {'g\u1ecdi', 't\u1eaft', 'c\u0169ng', 'ngh\u0129a'}
ALIAS_CLAUSE = {'h\u00fay', 't\u1ef1', 'hi\u1ec7u', 't\u00ean'}
ALIAS_PAIR = {
    ('t\u00ean', 'th\u1eadt'),
    ('bi\u1ec7t', 'danh'),
    ('b\u00ed', 'danh'),
    ('ngh\u1ec7', 'danh'),
    ('ph\u00e1p', 'danh'),
    ('\u0111\u1ea7y', '\u0111\u1ee7'),
    ('khai', 'sinh'),
    ('t\u00ean', 'g\u1ecdi'),
}


def definition_category(text):
    """The kind of thing a definition names: up to two words after the defining ' l\u00e0 ', leading
    articles and classifiers dropped ('Ph\u1edf l\u00e0 m\u1ed9t m\u00f3n \u0103n...' gives ('m\u00f3n', '\u0103n')).
    Alias clauses are skipped; None when no defining ' l\u00e0 ' remains."""
    parts = unicodedata.normalize('NFC', text).split(' l\u00e0 ')
    for index in range(1, len(parts)):
        before = words(' l\u00e0 '.join(parts[:index]))
        clause = words(' l\u00e0 '.join(parts[:index]).rsplit(',', 1)[-1])
        if before and (
            before[-1] in ALIAS_LAST
            or tuple(before[-2:]) in ALIAS_PAIR
            or (len(clause) == 1 and clause[0] in ALIAS_CLAUSE)
        ):
            continue
        tail = words(parts[index])
        while tail and tail[0] in LEADING:
            tail = tail[1:]
        return tuple(tail[:2]) or None
    return None


def category_match(prediction, reference):
    """1.0 when the answer names the same kind of thing as the reference, 0.0 when not;
    None when the reference has no defining ' l\u00e0 ' clause."""
    expected = definition_category(reference)
    if expected is None:
        return None
    found = definition_category(prediction)
    return float(found is not None and found[: len(expected)] == expected)

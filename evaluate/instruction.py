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
    trigrams = [tuple(p[i:i + 3]) for i in range(max(0, len(p) - 2))]
    return {'exact_match': float(p == r), 'token_f1': f1,
            'word_trigram_repeat': 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0,
            'replacement_characters': prediction.count('\ufffd')}

"""A topical Vietnamese-Wikipedia subset, not a native-authorship detector."""

import re
import unicodedata

DOMESTIC_INTRO = re.compile(r'\b(?:việt nam|người việt|hà nội|thành phố hồ chí minh|nam bộ|bắc bộ|trung bộ)\b', re.I)


def domestic_intro(article):
    windows = article.get('windows', [])
    return bool(windows and windows[0]['source_span'][0] < 350 and DOMESTIC_INTRO.search(windows[0]['text'][:1500]))


def residual_reason(text):
    if any(unicodedata.category(c) == 'Cf' for c in text):
        return 'invisible_format_control'
    words = re.findall(r'\w+', text.casefold())
    for i in range(len(words) - 3):
        if words[i : i + 2] == words[i + 2 : i + 4] and len(''.join(words[i : i + 2])) >= 5:
            return 'adjacent_repeated_two_words'
    return None


def select_windows(article):
    if not domestic_intro(article):
        return [], {'outside_domestic_intro': 1}
    kept, rejected = [], {}
    for window in article['windows']:
        reason = residual_reason(window['text'])
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            kept.append(window)
    return kept, rejected

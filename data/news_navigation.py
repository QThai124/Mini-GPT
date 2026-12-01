"""Opt-in exclusion of observed news-roundup transitions from continuous prose.

The rule identifies an explicit heading plus a semicolon-separated list, not
generic mentions of news. It does not claim that every roundup is a scrape error.
"""
import re
import unicodedata


ROUNDUP = re.compile(r'(?:^|(?<=[.!?])\s+|\n\s*)một\s+số\s+tin\s+tức\s+nổi\s+bật\s*:\s*', re.I)


def news_navigation_reason(text):
    normalized = unicodedata.normalize('NFC', text)
    for match in ROUNDUP.finditer(normalized):
        # The observed defect introduces at least three distinct headline items.
        tail = normalized[match.end():match.end()+600].split('\n', 1)[0]
        items = tail.split(';')
        if len(items) >= 3 and all(len(re.findall(r'\w+', s)) >= 3 for s in items[:3]):
            return 'explicit_news_roundup_transition'
    return None

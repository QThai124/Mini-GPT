"""Explicit publisher advertising containers, used only as exclusion evidence."""
import unicodedata
from collections import defaultdict
from data.news_html import ArticleParser


def advertising_blocks(html, publisher):
    if publisher != 'vnexpress.net':
        raise ValueError('Advertising layout not inspected for this publisher')
    parser=ArticleParser();parser.feed(html);parser.close()
    roots=[n for n in parser.nodes if 'box_quangcao' in n.attrs.get('class','').split()
           and any('fck_detail' in a.attrs.get('class','').split() for a in n.ancestors())]
    outer=[n for n in roots if not any(a in roots for a in list(n.ancestors())[1:])]
    return [' '.join(unicodedata.normalize('NFC',n.text()).split()) for n in outer if n.text().strip()]


class AdvertisingMatcher:
    """Find a literal 32-word span of a verified advertising block.

    Only case, Unicode composition and whitespace are normalized. Publisher
    identity and capture verification belong to the caller. Short brand names
    and general promotional vocabulary never suffice to reject a paragraph.
    """
    def __init__(self, blocks):
        self.anchors = defaultdict(dict)
        for index, text in enumerate(blocks):
            words = self.words(text)
            if len(words) < 32:
                raise ValueError('Advertising evidence must contain at least 32 words')
            for start in range(len(words) - 31):
                span = tuple(words[start:start + 32])
                self.anchors[span[:3]].setdefault(span, index)
        if not self.anchors:
            raise ValueError('No advertising evidence')

    @staticmethod
    def words(text):
        return unicodedata.normalize('NFC', text).casefold().split()

    def match(self, text):
        words = self.words(text)
        for start in range(len(words) - 31):
            candidates = self.anchors.get(tuple(words[start:start + 3]))
            if candidates:
                span = tuple(words[start:start + 32])
                if span in candidates:
                    return dict(evidence_index=candidates[span], word_start=start,
                                normalized_span=' '.join(span))
        return None

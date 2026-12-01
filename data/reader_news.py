"""Identity-checked prose from the newspaper's reader-letter section.

Extraction does not grant training admission: source review, duplicate/leakage
checks, and a frozen manifest are separate requirements. Source paragraphs are
preserved in source order, including a unique opening lead. Only an exact
body-paragraph duplicate lead is removed; headlines, credits and captions
are excluded. Reader letters often introduce their narrator in the lead.
"""
from datetime import datetime
import hashlib
import re
import unicodedata
from data.news_html import ArticleParser, body_paragraphs
from data.vnexpress_prose import canonical_article_url

# Literal publisher contact line observed as an ordinary body paragraph in an
# older article. Remove it only at the tail; never join prose across a match.
PUBLISHER_CONTACT_TAILS = frozenset({
    'Độc giả gọi vào số 09 6658 1270 để được hỗ trợ, giải đáp thắc mắc.',
    'Độc giả gọi vào số 09 6658 1270 để được hỗ trợ, giải đáp thắc mắc',
})

def _normal(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def extract_reader_article(html, expected_url, expected_title=None):
    url = canonical_article_url(expected_url)
    if url is None:
        raise ValueError('Invalid article URL')
    article_id = re.search(r'-(\d+)\.html$', url).group(1)
    parser = ArticleParser(); parser.feed(html); parser.close()
    def only(values, label):
        if len(values) != 1 or not values[0]:
            raise ValueError('Missing or ambiguous ' + label)
        return values[0]
    def meta(name):
        return only([n.attrs.get('content') for n in parser.nodes
                     if n.tag == 'meta' and n.attrs.get('name') == name], name)
    canonical = only([n.attrs.get('href') for n in parser.nodes
                      if n.tag == 'link' and n.attrs.get('rel') == 'canonical'], 'canonical')
    if (canonical_article_url(canonical) is None
            or re.search(r'-(\d+)\.html$', canonical).group(1) != article_id
            or meta('tt_article_id') != article_id):
        raise ValueError('Article identity mismatch')
    if meta('tt_category_id') != '1001014':
        raise ValueError('Article is outside the reader-letter section')
    breadcrumbs = [n for n in parser.nodes if n.tag == 'a'
                   and any('breadcrumb' in a.attrs.get('class', '').split() for a in n.ancestors())]
    if not any(_normal(n.text()) == 'Tâm sự' and n.attrs.get('href') in
               ['/tam-su', 'https://vnexpress.net/tam-su'] for n in breadcrumbs):
        raise ValueError('Missing reader-letter breadcrumb')
    title = only([_normal(n.text()) for n in parser.nodes if n.tag == 'h1'
                  and 'title-detail' in n.attrs.get('class', '').split()], 'headline')
    if expected_title is not None and title != _normal(expected_title):
        raise ValueError('Headline differs from captured list')
    published = meta('pubdate')
    date = datetime.fromisoformat(published)
    if date.tzinfo is None:
        raise ValueError('Publication date lacks timezone')
    paragraphs, excluded = body_paragraphs(html, 'vnexpress.net', include_description=False)
    # Check layout before restoring a lead: do not relocate a mid-body summary
    # or join text from a different page region into the narrative.
    leads = [n for n in parser.nodes if n.tag == 'p'
             and 'description' in n.attrs.get('class', '').split()]
    with_lead, _ = body_paragraphs(html, 'vnexpress.net', include_description=True)
    lead = dict(text=None, disposition='absent')
    if leads:
        if len(leads) != 1:
            raise ValueError('Ambiguous reader-letter lead')
        lead_text = _normal(leads[0].text())
        if not lead_text or with_lead != [lead_text] + paragraphs:
            raise ValueError('Lead is not a single opening paragraph in the verified body')
        if lead_text in paragraphs:
            lead = dict(text=lead_text, disposition='exact_body_duplicate_removed')
        else:
            paragraphs.insert(0, lead_text)
            excluded.remove(lead_text)
            lead = dict(text=lead_text, disposition='preserved_in_source_order')
    elif with_lead != paragraphs:
        raise ValueError('Inconsistent reader-letter body extraction')
    if any(p in PUBLISHER_CONTACT_TAILS for p in paragraphs[:-1]):
        raise ValueError('Publisher contact line interrupts the narrative')
    if paragraphs and paragraphs[-1] in PUBLISHER_CONTACT_TAILS:
        excluded.append(paragraphs.pop())
    if not paragraphs:
        raise ValueError('Empty narrative body')
    if len(set(paragraphs)) != len(paragraphs):
        raise ValueError('Repeated narrative paragraph')
    text = '\n'.join(paragraphs)
    spans = []; offset = 0
    for paragraph in paragraphs:
        spans.append([offset, offset + len(paragraph)])
        offset += len(paragraph) + 1
    return dict(url=url, canonical=canonical, article_id=article_id, title=title,
                published=published, section='Tâm sự', source_kind='newspaper_reader_letter',
                text=text, paragraphs=paragraphs, paragraph_spans=spans,
                text_sha256=hashlib.sha256(text.encode('utf8')).hexdigest(),
                lead=lead, extraction_policy='reader_letter_source_order_v2_unique_lead',
                excluded_paragraphs=excluded, accepted_for_training=False)

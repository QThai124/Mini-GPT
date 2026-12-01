"""Conservative surface filter for a narration-style diagnostic, not a quality judge."""
import re


def narration_rejection(text: str) -> str | None:
    """Keep complete, relatively short sentences without dialogue markup.

    This does not establish factuality, semantic coherence, or suitability for
    children. Source-work splits and manual sample review remain mandatory.
    """
    text = text.strip()
    if re.search(r'["“”«»„‟?!…:;]|(?:^|\s)[—–−-](?:\s|$)', text):
        return 'dialogue_or_complex_punctuation'
    if not text.endswith('.') or re.search(r'\.{2,}', text):
        return 'incomplete_or_ellipsis'
    sentences = [s.strip() for s in text[:-1].split('.') if s.strip()]
    lengths = [len(re.findall(r'[^\W\d_]+', s)) for s in sentences]
    if not 3 <= len(sentences) <= 12:
        return 'sentence_count'
    if min(lengths) < 5 or max(lengths) > 40 or sum(lengths)/len(lengths) > 25:
        return 'sentence_length'
    if not 50 <= sum(lengths) <= 220:
        return 'word_count'
    if re.match(r'(?i)^(nhưng|tuy nhiên|bởi vậy|vì vậy|vậy mà|vậy là|do đó|thế là|'
                r'điều đó|điều ấy|cái đó|cái ấy|hắn|y|nàng|họ|nó|chàng|'
                r'ông ta|bà ta|anh ta|cô ta|anh ấy|cô ấy|bà ấy|ông ấy)\b', text):
        return 'unresolved_opening_reference'
    if re.search(r'\d|[/\\@#<>*=]|https?\b|www\.', text):
        return 'numeric_or_export_markup'
    return None

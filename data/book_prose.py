"""Contiguous sentence windows from prose exports with flattened paragraphs."""
import re
import unicodedata

META = re.compile(r'https?://|www\.|mục lục|table of contents|tạo ebook|đánh máy|'
                  r'phát hành:|chào mừng các bạn|created by|converted to|copyright|'
                  r'ebook|biên tập:|minh họa:|chú thích:|nhà xuất bản|nxb\b|chương\s+\d|\*\*', re.I)
VI = set('ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ')


def normalize_book(text):
    text = unicodedata.normalize('NFC', text).replace('Ð', 'Đ').replace('ð', 'đ')
    text = text.replace('\xad', '').replace('\ufeff', '').replace('\u200b', '')
    text = re.sub(r'\s+', ' ', text).strip()
    return re.sub(r'\s+([,;:!?])', r'\1', text)


def sentence_windows(text, preferred=900, maximum=1600):
    """Yield exact, disjoint slices of normalized text; never join across gaps."""
    start = 0
    last = 0
    for match in re.finditer(r'[.!?…]+["”’\')]*\s+', text):
        end = match.end()
        if end - start > maximum and last > start:
            yield start, last, text[start:last].strip()
            start = last
        last = end
        if end - start >= preferred:
            yield start, end, text[start:end].strip()
            start = end
    if start < len(text):
        yield start, len(text), text[start:].strip()


def reject_book_window(text):
    if not 250 <= len(text) <= 1800: return 'length'
    if META.search(text): return 'metadata_or_masked_word'
    if '\ufffd' in text or re.search(r'[^\S ]', text): return 'encoding'
    alpha = sum(c.isalpha() for c in text)
    if not alpha or sum(c in VI for c in text.lower()) / alpha < .07: return 'language'
    if sum(c.isdigit() for c in text) / len(text) > .015: return 'numeric'
    if len(re.findall(r'[.!?…]', text)) < 3: return 'few_sentences'
    return None

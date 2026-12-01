"""Conservative article-level exclusions motivated by fixed source review."""
import re
import unicodedata

BUSINESS = ('sản phẩm', 'thương hiệu', 'khách hàng', 'doanh nghiệp', 'công ty', 'thiết bị')
MARKETING = ('hàng đầu', 'đột phá', 'chính hãng', 'showroom', 'giải thưởng', 'tech awards',
             'tiết kiệm năng lượng', 'khẳng định chất lượng', 'triển vọng kinh doanh',
             'mở ra cơ hội', 'tiềm năng', 'chiến lược')
DUPLICATE_FUNCTION_WORD = re.compile(
    r'\b(hoặc|và|của|trong|những|các|được|đã|sẽ|đang)\s+\1\b', re.I)


def article_rejection(title, windows):
    text = '\n'.join(w['text'] for w in windows)
    if any(unicodedata.category(c) == 'Cf' for c in text):
        return 'format_control_in_prose'
    if DUPLICATE_FUNCTION_WORD.search(text):
        return 'repeated_function_word'
    combined = (title+'\n'+text).casefold()
    if sum(x in combined for x in BUSINESS) >= 2 and sum(x in combined for x in MARKETING) >= 2:
        return 'promotional_language_density'
    return None

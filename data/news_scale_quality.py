"""Additional conservative checks identified in the broader news source review."""
import re
import unicodedata
from data.news_prose import reject_window, TONES

# This is a conservative shape check, not a spelling dictionary. It detects
# two vowel nuclei separated by a second onset, as in "antỉnh"/"xửtuyên".
# Unaccented foreign words remain permitted; accented loan words may be lost.
SYLLABLE = re.compile(r'^(?:ngh|ch|gh|gi|kh|ng|nh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?[aăâeêioôơuưy]+(?:ch|ng|nh|[ckmnpt])?$')


def reject_scale_article(title, text):
    """Exclude observable advertorial/service boilerplate without rewriting it."""
    if re.search(r'chuyên mục tư vấn pháp luật|tuổi trẻ sao|đăng ký tư vấn|tư vấn miễn phí|liên hệ đặt hàng', text, re.I):
        return 'service_boilerplate'
    if re.search(r'lựa chọn lý tưởng cho|sau (?:một )?thời gian ngắn sử dụng|ưu đãi độc quyền|đặt phòng ngay|giảm giá độc quyền|chỉ cần đăng ký dịch vụ|tính năng ưu việt|công thức sản phẩm', text, re.I):
        return 'advertorial_claim'
    if re.search(r'giải thưởng sẽ được trao|đăng nhập bằng tài khoản hội viên', text, re.I):
        return 'reward_campaign_instructions'
    if re.search(r'mức giá[^.!?\n]{0,100}(?:căn hộ|phòng ngủ)', text, re.I):
        return 'property_sales_offer'
    return None


def reject_scale_window(text):
    why = reject_window(text)
    if why:
        return why
    # Ambiguous alphanumeric joins are excluded, including some legitimate
    # identifiers. Do not guess whether a missing space belongs in the source.
    if any(a.islower() and b.isdigit() for a, b in zip(text, text[1:])):
        return 'letter_digit_join'
    if re.search(r'[^\W\d_]\.[^\W\d_]',text):
        return 'sentence_or_abbreviation_join'
    for word in re.findall(r'[^\W\d_]+',text.casefold()):
        if word.isascii(): continue
        base=unicodedata.normalize('NFC',''.join(c for c in unicodedata.normalize('NFD',word) if c not in TONES))
        if not SYLLABLE.fullmatch(base):return 'ambiguous_merged_syllables'
    if text.count('"') % 2 or text.count('“') != text.count('”'):
        return 'incomplete_double_quote'
    depth = 0
    for char in text:
        if char == '“': depth += 1
        elif char == '”':
            depth -= 1
            if depth < 0: return 'incomplete_double_quote'
    return None

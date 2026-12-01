"""Whole-article exclusions found during the fixed Dan Tri source review."""
import re
from data.continuation_quality import normalized
from data.vnexpress_refinement import article_rejection as base_rejection
from data.news_scale_quality import reject_scale_article

JOINED_TITLE = re.compile(r'\b(?:PGS|GS|TS|ThS|THS)(?=[A-ZĐÀ-Ỹ][a-zà-ỹ])')
PRODUCT = re.compile(r'\b(?:sản phẩm|thương hiệu)\b', re.I)
ENDORSEMENT = re.compile(r'\b(?:tin chọn|khuyên dùng|ưu tiên lựa chọn|hợp khẩu vị|chất lượng vượt trội|công thức sản phẩm|tiên phong|độc quyền|hiệu quả rõ rệt|kết hợp hoàn hảo|chinh phục[^.!?\n]{0,60}người tiêu dùng)\b', re.I)
MISSING_SEPARATOR = re.compile(r'[.!?](?=[A-ZĐÀ-Ỹ][a-zà-ỹ])|[,;:!?](?=[a-zà-ỹ])')


def article_rejection(title, windows):
    text='\n'.join(w['text'] for w in windows)
    combined=title+'\n'+text
    # IPA/modifier letters in otherwise Vietnamese prose can be damaged glyphs
    # (e.g. ɫhông). Drop the article; never guess and replace the source letter.
    if any(c.isalpha() and (0x0250<=ord(c)<=0x02ff or 0x1d00<=ord(c)<=0x1dbf) for c in combined):
        return 'phonetic_or_modifier_letter_in_prose'
    if JOINED_TITLE.search(combined):
        return 'joined_title_or_organization'
    if MISSING_SEPARATOR.search(text):
        return 'missing_sentence_or_clause_separator'
    if re.search(r'\(ảnh\b|\btrong ảnh là\b',text,re.I):
        return 'residual_photo_caption'
    words=normalized(text).split()
    grams=[tuple(words[i:i+8]) for i in range(len(words)-7)]
    if grams and 1-len(set(grams))/len(grams)>.08:
        return 'repeated_article_phrases'
    if len(re.findall(r'\b[A-Z]\d{2}\b',text))>=3 and re.search(r'điểm|xét tuyển',text,re.I):
        return 'admission_score_listing'
    if sum(bool(re.match(r'[^.!?:\n]{1,70}:',p)) for p in text.splitlines())>=3:
        return 'multiple_labelled_items'
    reason=base_rejection(title,windows) or reject_scale_article(title,text)
    if reason:return reason
    if PRODUCT.search(combined) and ENDORSEMENT.search(combined):
        return 'product_endorsement_copy'
    if PRODUCT.search(combined) and re.search(r'\b(?:khách hàng|người tiêu dùng)\b',combined,re.I):
        return 'product_customer_profile'
    return None

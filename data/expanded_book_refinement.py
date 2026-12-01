"""Additional corpus filters identified in the fixed 48-example review."""
import re
import unicodedata

from data.book_prose import VI

TONE_MARKS=set('\u0300\u0301\u0303\u0309\u0323')
TONE_CHARS=''.join(sorted(c for c in VI if any(x in TONE_MARKS for x in unicodedata.normalize('NFD',c))))
MULTITONE=re.compile(r'\b[^\W\d_]*['+TONE_CHARS+r'][^\W\d_]*['+TONE_CHARS+r'][^\W\d_]*\b',re.I)
CHAPTER=re.compile(r'\bchương\s+(?:[ivxlcdm]+|\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b',re.I)
VERSE_WORK=re.compile(r'tây sương ký|vương thực phủ|truyện kiều|chinh phụ ngâm|lục vân tiên|cung oán ngâm|tuyển tập thơ|thi tuyển',re.I)


def reject_refined_window(text):
    if CHAPTER.search(text):return 'chapter_heading'
    if re.search(r'(?:\d[^\W\d_]|[^\W\d_]\d)',text):return 'digit_letter_ocr'
    if len(re.findall(r'[,;:!?][^\W\d_]',text))>=3:return 'merged_punctuation'
    if re.search(r'\b(?:giao hợp|làm tình|dương vật|âm đạo|cực khoái|thủ dâm)\b',text,re.I):return 'explicit_scene'
    if re.search(r'nhấp nhô|rên rỉ',text,re.I) and re.search(r'thở hổn hển|giường|cởi quần',text,re.I):return 'explicit_scene'
    return None


def reject_source_work(attribution, windows):
    if VERSE_WORK.search(attribution):return 'verse_or_play',0,0
    total=0;bad=0
    for _,_,text in windows:
        total+=1;bad+=bool(MULTITONE.search(text))
    if bad>=3 and bad/max(1,total)>=.05:return 'frequent_ocr_corruption',bad,total
    return None,bad,total

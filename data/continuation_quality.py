"""Conservative surface filters for a narrative-data pilot, not a semantic judge."""
import re
import unicodedata


def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold())


def reject_story(row):
    vi, en = row.get('vi'), row.get('en')
    if not isinstance(vi,str) or not isinstance(en,str): return 'invalid'
    if not 350 <= len(vi) <= 2200: return 'length'
    if not .6 <= len(vi)/max(1,len(en)) <= 2.8: return 'translation_length'
    if not re.search(r'\b(boy|girl|kid|child|children|family)\b',en[:250],re.I): return 'nonhuman_lead'
    if any(s in vi for s in ['\ufffd','http','<|','```','[INST]']): return 'markup'
    if vi.rstrip()[-1] not in '.!?"”’': return 'unfinished'
    if sum(ord(c)>127 and c.isalpha() for c in vi)/len(vi)<.06: return 'language_surface'
    if re.search(r'\b(ông|bà|anh ta|anh ấy|chị ta)\b',vi,re.I): return 'adult_pronoun_in_child_pilot'
    if re.search(r'\b(chết|giết|máu|hôn môi|khỏa thân|tình dục)\b',vi,re.I): return 'outside_everyday_scope'
    ws=words(vi)
    grams=[tuple(ws[i:i+8]) for i in range(len(ws)-7)]
    if grams and 1-len(set(grams))/len(grams)>.08: return 'repetition'
    if re.search(r'\b(as an ai|language model|translation|chapter|once upon)\b',vi,re.I): return 'translation_residue'
    return None


def normalized(text):
    return ' '.join(words(text))


def narrative_segments(text):
    """Keep the original and two contiguous paragraph suffixes, never splice prose."""
    result=[text]
    paragraphs=text.splitlines()
    eligible=[]
    for i in range(1,len(paragraphs)):
        tail='\n'.join(paragraphs[i:]).strip()
        if 200<=len(tail)<=1200 and re.match(r'[^\W\d_]',tail, re.UNICODE): eligible.append(tail)
    if eligible:
        result.append(eligible[0])
        if len(eligible)>1: result.append(eligible[len(eligible)//2])
    return list(dict.fromkeys(result))

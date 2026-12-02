"""Conservative spacing-defect signals; foreign tone-bearing names are allowed."""
import re

TONE_LETTERS = frozenset('àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ')
WORDS = re.compile(r'[^\W\d_]+', re.UNICODE)
GLUED_PUNCTUATION = re.compile(r'[,;:!?](?=[a-zà-ỹ])')


def spacing_signals(text):
    words = [word for word in WORDS.findall(text)
             if sum(c in TONE_LETTERS for c in word.casefold()) >= 2]
    return dict(multi_tone_words=words, glued_punctuation=len(GLUED_PUNCTUATION.findall(text)))


def dense_spacing_errors(text):
    signals = spacing_signals(text)
    punct = signals['glued_punctuation']
    # Multiple tones alone also occur in legitimate foreign transliterations.
    return punct >= 3 or (punct >= 2 and bool(signals['multi_tone_words']))

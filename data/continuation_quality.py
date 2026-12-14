"""Word splitting and normalization shared by the data builders and audits."""
import re
import unicodedata


def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold())


def normalized(text):
    return ' '.join(words(text))

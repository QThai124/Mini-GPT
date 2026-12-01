"""Reject visible extraction defects without guessing replacement story text."""
import re
import unicodedata
from data.prose_spacing import dense_spacing_errors

NUMBER_RUN = re.compile(r'(?<!\w)\d{1,3}\s+\d{1,3}(?!\w)')
REPEATED_FUNCTION = re.compile(r'\b(và|của|được|những|các|đã|sẽ)\s+\1\b', re.I)
MISSING_SEPARATOR = re.compile(r'(?<=[^\W\d_])[.!?,;:](?=[^\W\d_]{2})')


def rejection(text):
    """Reasons are heuristic exclusions, not proof other text is error-free.

    Consecutive bare numbers caught page numbers/OCR in this source. Real
    numeric lists can also be excluded. Single amounts and legitimate
    reduplication such as 'trong trong' are preserved.
    """
    if any(unicodedata.category(char) == 'Cf' for char in text):
        return 'format_control'
    if NUMBER_RUN.search(text):
        return 'bare_number_run'
    if REPEATED_FUNCTION.search(text):
        return 'repeated_function_word'
    if dense_spacing_errors(text) or len(MISSING_SEPARATOR.findall(text)) >= 3:
        return 'dense_spacing_errors'
    return None

"""Text normalisation used by all new (Phase 1+) code. Keeps digits and units."""

import re
import unicodedata

_UNIT_GAP = re.compile(r"(\d)\s+(w|watt|watts|ml|l|oz|fl|g|kg|lb|lbs|mm|cm|m|in|inch|ft|gb|tb|mah|v|hz|pack|pk|ct|count)\b")


def clean_text_v2(text: str) -> str:
    """v2: Unicode-normalise, lowercase, keep letters and digits, keep decimal points
    inside numbers, attach units to their numbers ("900 w" -> "900w"), collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d)[.,](?=\d)", "qxdecimalq", text)  # protect 2.5 and 1,000
    text = re.sub(r"[^\w\s]|_", " ", text)
    text = text.replace("qxdecimalq", ".")
    text = _UNIT_GAP.sub(r"\1\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

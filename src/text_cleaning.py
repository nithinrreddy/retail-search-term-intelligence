"""Text cleaning for search queries.

Two cleaners exist on purpose:

- ``clean_text`` (v1) is the original cleaner. It removes digits and punctuation.
  It is kept unchanged so the historical synthetic-benchmark numbers still
  reproduce exactly (see docs/phase0_audit.md, finding F6).
- ``clean_text_v2`` keeps digits and joins numbers to their units, so
  "900W", "30ml" and "size 11" survive. All new work uses v2.

NLTK resources are loaded lazily, only when ``tokenize`` is called. Importing
this module never touches the network (audit finding F2).
"""

import re
from functools import lru_cache


def clean_text(text: str) -> str:
    """v1 (historical): lowercase, strip punctuation AND digits, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


from searchguard.text import clean_text_v2  # noqa: E402,F401  (v2 lives in the package)


@lru_cache(maxsize=1)
def _stop_words() -> frozenset:
    """Load NLTK stopwords on first use. Raises a clear error instead of downloading."""
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except LookupError as error:
        raise RuntimeError(
            "NLTK 'stopwords' corpus is not installed. Install it once with:\n"
            "    python -m nltk.downloader stopwords punkt_tab"
        ) from error


def tokenize(text: str, remove_stopwords: bool = True, version: int = 1) -> list:
    """Tokenise with the v1 or v2 cleaner. Needs NLTK data only when called."""
    from nltk.tokenize import word_tokenize

    cleaned = clean_text(text) if version == 1 else clean_text_v2(text)
    try:
        tokens = word_tokenize(cleaned)
    except LookupError as error:
        raise RuntimeError(
            "NLTK 'punkt_tab' tokenizer is not installed. Install it once with:\n"
            "    python -m nltk.downloader stopwords punkt_tab"
        ) from error
    if remove_stopwords:
        stop = _stop_words()
        tokens = [t for t in tokens if t not in stop]
    return tokens


if __name__ == "__main__":
    samples = [
        "Running Shoes!!",
        "Vitamin C Serum for Dark Spots (30ml)",
        "ProBlend 900 W Blender",
        "  extra   spaces   here  ",
        "123 running shoes 2024",
        "AA batteries 2.5 v, 24 pack",
    ]
    for s in samples:
        print(f"{s!r:42} v1: {clean_text(s)!r:32} v2: {clean_text_v2(s)!r}")

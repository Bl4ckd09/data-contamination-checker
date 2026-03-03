"""Text normalization and tokenization utilities."""

from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")


def normalize_text(text: str, lowercase: bool = True) -> str:
    """Normalize whitespace and optionally lowercase a text sample."""
    normalized = _WHITESPACE_RE.sub(" ", text.strip())
    return normalized.lower() if lowercase else normalized


def word_tokens(text: str) -> list[str]:
    """Split text into simple alphanumeric word tokens."""
    return _TOKEN_RE.findall(normalize_text(text, lowercase=True))


def char_ngrams(text: str, ngram_size: int) -> set[str]:
    """Generate character n-grams from normalized text."""
    if ngram_size <= 0:
        raise ValueError("ngram_size must be positive")

    normalized = normalize_text(text, lowercase=True)
    if not normalized:
        return set()

    if len(normalized) <= ngram_size:
        return {normalized}

    return {
        normalized[idx : idx + ngram_size]
        for idx in range(len(normalized) - ngram_size + 1)
    }


def short_snippet(text: str, max_len: int = 180) -> str:
    """Trim text to a short snippet for output reports."""
    cleaned = normalize_text(text, lowercase=False)
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[: max_len - 3]}..."

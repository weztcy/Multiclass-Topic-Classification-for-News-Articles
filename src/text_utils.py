"""Text normalization and preprocessing helpers for AG News."""

from __future__ import annotations

import html
import re
import unicodedata

# Broken numeric entities observed in AG News (missing leading '&', e.g., '#39;', '#36;', '#151;')
_BROKEN_NUMERIC_ENTITY_RE = re.compile(r"(?<!&)#(\d{2,4});")

# Known HTML markup tags exposed after html.unescape (preserve non-tag tokens like <MSFT.O>)
_HTML_TAG_RE = re.compile(
    r"</?(?:a|b|big|blockquote|br|cite|code|div|em|font|h[1-6]|hr|i|img|li|nobr|ol|p|pre|s|small|span|strong|sub|sup|table|td|th|tr|u|ul)\b[^>]*>",
    flags=re.IGNORECASE,
)

# Backslash line-break or escaped punctuation artifacts in AG News (e.g., '\\', '\$', 'word\word')
_ESCAPED_DOLLAR_RE = re.compile(r"\\+\$")
_BACKSLASH_RE = re.compile(r"\\+")
_WHITESPACE_RE = re.compile(r"\s+")


def make_norm_key(text: str) -> str:
    """Create canonical deduplication/leakage key using Unicode NFKC, casefold, and whitespace collapse."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _replace_broken_entity(match: re.Match[str]) -> str:
    code = int(match.group(1))
    # Only decode plausible Unicode/ASCII/cp1252 entity code points found in AG News
    if 32 <= code <= 8500:
        return html.unescape(f"&#{code};")
    return match.group(0)


def preprocess_text(text: str) -> str:
    """Clean AG News markup/backslash artifacts while keeping informative terms, numbers, and acronyms.

    Steps:
    1. Unicode NFKC normalization.
    2. Decode broken numeric entities like '#39;' -> '\'' and '#36;' -> '$'.
    3. Unescape standard HTML entities ('&lt;', '&gt;', '&amp;', etc.).
    4. Strip actual HTML markup tags ('<b>', '</b>', '<a href=...>', '<font ...>', '<br>', etc.)
       while preserving ticker-like bracketed symbols such as '<MSFT.O>'.
    5. Convert '\\$' -> '$' and remaining '\\' line-break artifacts to spaces.
    6. Collapse repeated whitespace into single spaces.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string input, got {type(text).__name__}")
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _BROKEN_NUMERIC_ENTITY_RE.sub(_replace_broken_entity, cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _ESCAPED_DOLLAR_RE.sub("$", cleaned)
    cleaned = _BACKSLASH_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def word_count(text: str) -> int:
    """Count whitespace-delimited words after basic stripping."""
    stripped = text.strip()
    return len(stripped.split()) if stripped else 0

"""Shares of characters by Unicode script.

Common and Inherited characters (spaces, digits, punctuation, the danda, ZWJ/ZWNJ) belong to no one script and are left
out of the shares.
"""

from collections import Counter

import regex

SCRIPTS = (
    "Latin", "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam",
    "Arabic", "Ol_Chiki", "Meetei_Mayek", "Sinhala", "Cyrillic", "Greek", "Hebrew", "Thai", "Han", "Hiragana",
    "Katakana", "Hangul",
)
_NEUTRAL = regex.compile(r"[\p{Script=Common}\p{Script=Inherited}\p{Script=Unknown}]")
_PATTERNS = [(name, regex.compile(rf"\p{{Script={name}}}")) for name in SCRIPTS]
_CACHE: dict[str, str | None] = {}


def _script(char: str) -> str | None:
    if char not in _CACHE:
        if _NEUTRAL.match(char):
            _CACHE[char] = None
        else:
            _CACHE[char] = next((name for name, pattern in _PATTERNS if pattern.match(char)), "Other")
    return _CACHE[char]


def script_counts(text: str) -> Counter:
    """Characters per script, neutral characters left out."""
    counts = Counter()
    for char, n in Counter(text).items():
        name = _script(char)
        if name:
            counts[name] += n
    return counts


def script_profile(text: str) -> dict[str, float]:
    counts = script_counts(text)
    total = sum(counts.values())
    return {name: n / total for name, n in counts.most_common()}


def script_purity(text: str, expected: str) -> float:
    """The share of script characters that are in ``expected``; 0 for a text without any."""
    if expected not in SCRIPTS:
        raise ValueError(f"unknown script {expected!r}")
    return script_profile(text).get(expected, 0.0)

"""Fertility units: what a token count is divided by. All units are counted on NFC text.

For ``code`` and ``json``, spacing between punctuation marks does not change the count. Some pygments
tokens that are not punctuation can still depend on it: "@name" is one token, "@ name" two, and a
whole Rust "#[...]" attribute is one.
"""
import unicodedata

import regex
from pygments.lexers import get_lexer_by_name
from pygments.lexers.data import JsonLexer
from pygments.token import Punctuation

UNIT_KINDS = ("word", "faithful", "code", "latex", "json")

# A run of letters, marks, numbers and the joiners ZWNJ/ZWJ (invisible, so they do not break a word),
# or any other single character that is neither space nor a format character.
_FAITHFUL = regex.compile(r"[\p{L}\p{M}\p{N}\u200c\u200d]+|[^\s\p{L}\p{M}\p{N}\p{Cf}]")
_JOINERS = "\u200c\u200d"
# a command, an escaped character, a word, a number, or any other single non-space character
_LATEX = regex.compile(r"\\[A-Za-z]+|\\.|[A-Za-z]+|\d+(?:\.\d+)?|[^\sA-Za-z\d]")


def check_kind(kind: str, lexer: str | None) -> None:
    """Raise ValueError for an unknown unit kind, or for code units with no lexer."""
    if kind not in UNIT_KINDS:
        raise ValueError(f"unknown unit kind {kind!r}; expected one of UNIT_KINDS {UNIT_KINDS}")
    if kind == "code" and lexer is None:
        raise ValueError("code units need a pygments lexer name, e.g. lexer='python'")


def count_units(text: str, kind: str, *, lexer: str | None = None) -> int:
    """The number of units of one kind in ``text``. ``lexer`` is a pygments name, used for code only."""
    check_kind(kind, lexer)
    text = unicodedata.normalize("NFC", text)
    if kind == "word":
        return len(text.split())
    if kind == "faithful":
        # a run made only of joiners is not a unit
        return sum(1 for run in _FAITHFUL.findall(text) if run.strip(_JOINERS))
    if kind == "latex":
        return len(_LATEX.findall(text))
    return _count_lexemes(text, JsonLexer() if kind == "json" else get_lexer_by_name(lexer))


def _count_lexemes(text: str, lexer) -> int:
    """pygments' tokens, except that each punctuation character counts on its own.

    Lexers merge adjacent punctuation ("}}" or ":{" in JSON, "]]" in C) into one token only when
    nothing separates it, so counting such tokens as one would make the total depend on spacing.
    """
    count = 0
    for kind, value in lexer.get_tokens(text):
        if value.strip():
            count += sum(not char.isspace() for char in value) if kind in Punctuation else 1
    return count

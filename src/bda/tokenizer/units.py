"""Fertility units: what a token count is divided by. All units are counted on NFC text."""
import unicodedata

import regex
from pygments.lexers import get_lexer_by_name
from pygments.lexers.data import JsonLexer

UNIT_KINDS = ("word", "faithful", "code", "latex", "json")

# a run of letters, marks and numbers, or any other single non-space character
_FAITHFUL = regex.compile(r"[\p{L}\p{M}\p{N}]+|[^\s\p{L}\p{M}\p{N}]")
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
        return len(_FAITHFUL.findall(text))
    if kind == "latex":
        return len(_LATEX.findall(text))
    # Units are pygments' own tokens. JsonLexer merges adjacent punctuation ("}}", or ":{" in compact
    # JSON) into one token, so a JSON count depends on how the text is spaced.
    lex = JsonLexer() if kind == "json" else get_lexer_by_name(lexer)
    return sum(1 for _, value in lex.get_tokens(text) if value.strip())

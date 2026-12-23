"""Fertility units: what a token count is divided by. All units are counted on NFC text.

For ``code`` and ``json``, spacing between brackets and separators does not change the count.

Known limit: decorators, annotations and attributes are pygments tokens of their own, so their count can
still depend on spacing. "@name" is one unit and "@ name" two (Python, Java), and a Rust "#[derive(Debug)]"
is fewer units than "# [ derive ( Debug ) ]".
"""
import functools
import unicodedata

import regex
from pygments.lexers import get_lexer_by_name
from pygments.token import Punctuation

UNIT_KINDS = ("word", "faithful", "code", "latex", "json")

# A run of letters, marks, numbers and the joiners ZWNJ/ZWJ (invisible, so they do not break a word),
# or any other single character that is neither space nor a format character.
_FAITHFUL = regex.compile(r"[\p{L}\p{M}\p{N}\u200c\u200d]+|[^\s\p{L}\p{M}\p{N}\p{Cf}]")
_JOINERS = "\u200c\u200d"
# brackets and separators, which lexers may merge when they touch
_SPLITTABLE = frozenset("()[]{},;:")
# a command, an escaped character, a word, a number, or any other single non-space character
_LATEX = regex.compile(r"\\[A-Za-z]+|\\.|[A-Za-z]+|\d+(?:\.\d+)?|[^\sA-Za-z\d]")


def check_kind(kind: str, lexer: str | None) -> None:
    """Raise ValueError for an unknown unit kind, or for code units with a missing or unknown lexer name."""
    if kind not in UNIT_KINDS:
        raise ValueError(f"unknown unit kind {kind!r}; expected one of UNIT_KINDS {UNIT_KINDS}")
    if kind == "code" and lexer is None:
        raise ValueError("code units need a pygments lexer name, e.g. lexer='python'")
    if kind == "code":
        cached_lexer(lexer)  # pygments' ClassNotFound is a ValueError, so a misspelled name fails here


@functools.cache
def cached_lexer(name: str, **options):
    """One lexer per name and options: E3 reads thousands of files, and looking a lexer up each time is slow."""
    return get_lexer_by_name(name, **options)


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
    return _count_lexemes(text, cached_lexer("json") if kind == "json" else cached_lexer(lexer))


def _count_lexemes(text: str, lexer) -> int:
    """pygments' tokens, except that merged brackets and separators count one each.

    Lexers merge adjacent ones ("}}" or ":{" in JSON, "]]" in C) into one token only when nothing
    separates them, so counting such a token as one would make the total depend on spacing. Other
    punctuation ("=>", "...", "->", "::") is a single lexeme and stays one unit.
    """
    count = 0
    for kind, value in lexer.get_tokens(text):
        chars = "".join(value.split())
        if not chars:
            continue
        split = kind in Punctuation and chars != "::" and _SPLITTABLE.issuperset(chars)
        count += len(chars) if split else 1
    return count

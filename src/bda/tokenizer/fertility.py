"""Fertility: tokens per unit, summed over a corpus."""
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from bda.tokenizer.units import check_kind, count_units


@dataclass
class Counter:
    """A tokenizer reduced to what fertility needs: text to token count, without special tokens."""

    name: str
    encode_len: Callable[[str], int]


def fertility(counter: Counter, texts: Iterable[str], kind: str, *, lexer: str | None = None) -> dict:
    """Total tokens over total units (never a mean of per-document ratios).

    A document with no units (empty or whitespace only, for example) is skipped: it adds to neither
    total and is reported in ``skipped``. ``counter.encode_len`` gets the raw text, not an NFC copy,
    to match the lab's reference measurement and so that the tokenizer's own normalisation is part of
    what is measured; units and ``chars`` are counted on NFC text.
    When nothing is counted (no texts, or every one skipped), ``fertility`` and ``tokens_per_char``
    are None.
    """
    check_kind(kind, lexer)
    tokens = units = chars = docs = skipped = 0
    for text in texts:
        n = count_units(text, kind, lexer=lexer)
        if n == 0:
            skipped += 1
            continue
        tokens += counter.encode_len(text)
        units += n
        chars += len(unicodedata.normalize("NFC", text))
        docs += 1
    return {
        "tokens": tokens,
        "units": units,
        "docs": docs,
        "skipped": skipped,
        "fertility": tokens / units if units else None,
        "chars": chars,
        "tokens_per_char": tokens / chars if chars else None,
    }

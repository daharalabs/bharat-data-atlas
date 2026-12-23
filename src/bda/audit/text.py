"""The normalisation and word definition the audits share."""

import unicodedata

import regex

# a word keeps inner hyphens, apostrophes and dots ("don't", "3.14", a GUID); \w covers marks and the joiners
WORD = regex.compile(r"\w+(?:[-'’.]\w+)*")


def normalise(text: str) -> str:
    """NFC, lower case."""
    return unicodedata.normalize("NFC", text).lower()


def words(text: str) -> list[str]:
    return WORD.findall(normalise(text))

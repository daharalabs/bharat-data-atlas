"""Counts of Indian personal identifiers. Only counts are kept: a matched string is never stored or printed.

These are pattern matches, not confirmed identifiers. About one in ten arbitrary 12-digit numbers passes the Verhoeff
check, so the Aadhaar count is an upper bound, and a 10-digit number starting 6-9 need not be a phone number. Digits are
ASCII only.
"""

import re

_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5), (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7), (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3), (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4), (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7), (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

# 12 digits, the first 2-9 (UIDAI issues none starting 0 or 1), plain or 4-4-4 with one kind of separator, and not part
# of a longer run of digit groups
_AADHAAR = re.compile(r"(?<![0-9])(?<![0-9][ -])([2-9][0-9]{3})([ -]?)([0-9]{4})\2([0-9]{4})(?![ -]?[0-9])")
_PAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])")
_MOBILE = re.compile(r"(?<![0-9])(?:\+91[\s-]?)?[6-9][0-9]{9}(?![0-9])")
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}")


def verhoeff_valid(number: str) -> bool:
    """Whether the last digit of ``number`` is its Verhoeff check digit."""
    checksum = 0
    for i, digit in enumerate(reversed(number)):
        checksum = _D[checksum][_P[i % 8][int(digit)]]
    return checksum == 0


def pii_hits(text: str) -> dict:
    """Matches per type: ``aadhaar``, ``pan``, ``mobile``, ``email``."""
    aadhaar = sum(verhoeff_valid(m[1] + m[3] + m[4]) for m in _AADHAAR.finditer(text))
    return {
        "aadhaar": aadhaar,
        "pan": len(_PAN.findall(text)),
        "mobile": len(_MOBILE.findall(text)),
        "email": len(_EMAIL.findall(text)) if "@" in text else 0,
    }

"""Exact and near-duplicate rates.

Near duplicates are found with MinHash LSH (datasketch) over word 5-gram shingles, and every candidate is checked by its
true Jaccard similarity. The word 5-gram shingle and the 0.8 threshold are the prose rule of Team 1's dedup design in
the ERA V5 course lab (``teams/01-data-a/dedup``), re-implemented here; the lab compares every pair exactly and sets a
minimum length, which this audit does not. A document counts as a duplicate when it is one of
an earlier document that was kept, so the first copy is never counted. The rate grows with the number of documents
compared, so rates are comparable only between samples of about the same size.
"""

import hashlib
import unicodedata
from collections.abc import Iterable

from datasketch import MinHash, MinHashLSH

from bda.audit.text import words


def exact_key(text: str) -> bytes:
    """sha256 of the NFC text with runs of whitespace collapsed."""
    return hashlib.sha256(" ".join(unicodedata.normalize("NFC", text).split()).encode()).digest()


def exact_dup_rate(texts: Iterable[str]) -> float:
    """The share of documents that repeat an earlier one."""
    keys = [exact_key(text) for text in texts]
    return (len(keys) - len(set(keys))) / len(keys) if keys else 0.0


def shingles(text: str, size: int = 5) -> set[str]:
    tokens = words(text)
    if not tokens:  # punctuation or symbols only: the document is its own shingle
        return {" ".join(text.split())}
    return {" ".join(tokens[i : i + size]) for i in range(max(1, len(tokens) - size + 1))}


class NearDupIndex:
    """The documents kept so far, to ask of each new one whether it repeats one of them: the same text
    (``exact_key``), or a Jaccard similarity of at least ``threshold``. Candidates come from MinHash LSH and are
    checked by their true Jaccard similarity.
    """

    def __init__(self, *, shingle: int = 5, num_perm: int = 112, bands: int = 14, rows: int = 8,
                 threshold: float = 0.8):
        self.shingle, self.threshold = shingle, threshold
        self._lsh = MinHashLSH(num_perm=num_perm, params=(bands, rows))
        self._empty = MinHash(num_perm=num_perm)
        self._kept: list[set[int]] = []
        self._seen: dict[bytes, int] = {}  # exact_key to the kept document it is, or repeats

    def add(self, text: str) -> int | None:
        """The number, counting the kept documents from 0, of the one that ``text`` duplicates; else None, and
        ``text`` is kept.
        """
        key = exact_key(text)
        if key in self._seen:
            return self._seen[key]
        grams = shingles(text, self.shingle)
        signature = self._empty.copy()
        signature.update_batch([gram.encode() for gram in grams])
        hashes = {hash(gram) for gram in grams}
        for candidate in sorted(self._lsh.query(signature)):
            other = self._kept[candidate]
            both = len(hashes & other)
            if both / (len(hashes) + len(other) - both) >= self.threshold:
                self._seen[key] = candidate
                return candidate
        self._seen[key] = len(self._kept)
        self._lsh.insert(len(self._kept), signature)
        self._kept.append(hashes)
        return None


def near_dup_flags(
    texts: Iterable[str], *, shingle: int = 5, num_perm: int = 112, bands: int = 14, rows: int = 8,
    threshold: float = 0.8,
) -> list[bool]:
    """For each document, whether an earlier kept document has Jaccard similarity of at least ``threshold`` with it."""
    index = NearDupIndex(shingle=shingle, num_perm=num_perm, bands=bands, rows=rows, threshold=threshold)
    return [index.add(text) is not None for text in texts]


def near_dup_rate(texts: Iterable[str], **params) -> float:
    """The share of documents flagged by ``near_dup_flags``; exact duplicates are among them."""
    flags = near_dup_flags(texts, **params)
    return sum(flags) / len(flags) if flags else 0.0

"""Lexical signals that machine-translated text tends to lower: type-token ratio and unigram entropy.

Both depend on how much text is measured, so a fixed window of words is used; both also depend on the language's
morphology, so compare them within one language only. LaBSE cross-lingual matching is left to E5.
"""

import math
from collections import Counter

from bda.audit.text import words

WINDOW = 100_000  # words


def translationese_signals(text: str, *, max_words: int = WINDOW) -> dict:
    """``ttr``, ``unigram_entropy`` (bits) and ``words``, over the first ``max_words`` words of ``text``."""
    tokens = words(text)[:max_words]
    if not tokens:
        return {"ttr": 0.0, "unigram_entropy": 0.0, "words": 0}
    counts = Counter(tokens)
    n = len(tokens)
    entropy = -sum(c / n * math.log2(c / n) for c in counts.values())
    return {"ttr": len(counts) / n, "unigram_entropy": entropy + 0.0, "words": n}

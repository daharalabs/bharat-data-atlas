"""The Gopher and C4 heuristic filters, re-implemented, with English-original and script-aware profiles.

Sources:

- Gopher quality and repetition: Rae et al. 2021, "Scaling Language Models: Methods, Analysis & Insights from
  Training Gopher", App. A.1.1.
- C4: Raffel et al. 2020, "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
  section 2.2.
- The thresholds are the defaults of datatrove (Apache-2.0, huggingface/datatrove,
  ``pipeline/filters/{gopher_quality_filter,gopher_repetition_filter,c4_filters}.py``) as recorded in this project's
  plan. They have not been compared with datatrove's source at a pinned commit, and the counting details below are
  this implementation's own: results are not promised to match datatrove document for document.

Where this differs, or makes a choice the sources leave open:

- A word is a whitespace-separated token, so punctuation stays attached to it (datatrove uses a word tokenizer).
  Stop words are matched after NFC and lower-casing, and count once each however often they occur.
- Bullet-start and ellipsis-end shares are over the non-blank lines.
- A duplicate line or paragraph is each copy after the first. The top n-gram share needs the n-gram to occur twice.
  Duplicated n-gram characters are those of each later occurrence, without overlap.
- C4 is applied to a whole document: it fails if fewer than 5 sentences are in the lines that survive. Sentences are
  counted by terminal punctuation (not nltk punkt). C4's bad-words list is left out, since it is English only.

The filters only read the text; they never change it.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import regex

from bda.audit.text import normalise

THRESHOLDS: dict[str, float | int | tuple] = {
    "min_words": 50,
    "max_words": 100_000,
    "min_mean_word_length": 3,
    "max_mean_word_length": 10,
    "max_symbol_word_ratio": 0.1,
    "symbols": ("#", "...", "…"),
    "bullets": ("•", "‣", "◦", "⁃", "∙", "▪", "▫", "●", "-", "*"),
    "max_bullet_lines": 0.9,
    "max_ellipsis_lines": 0.3,
    "min_alpha_words": 0.8,
    "min_stop_words": 2,
    "max_dup_line_frac": 0.3,
    "max_dup_para_frac": 0.3,
    "max_dup_line_char_frac": 0.2,
    "max_dup_para_char_frac": 0.2,
    "top_ngrams": ((2, 0.20), (3, 0.18), (4, 0.16)),
    "dup_ngrams": ((5, 0.15), (6, 0.14), (7, 0.13), (8, 0.12), (9, 0.11), (10, 0.10)),
    "c4_min_words_per_line": 3,
    "c4_min_sentences": 5,
    "c4_max_word_chars": 1000,
    "c4_line_phrases": (
        "javascript",
        "terms of use",
        "privacy policy",
        "cookie policy",
        "uses cookies",
        "use of cookies",
        "use cookies",
    ),
    "c4_document_phrases": (("lorem_ipsum", "lorem ipsum"), ("curly_bracket", "{")),
}

_ALPHA = {"ascii_alpha": regex.compile(r"[A-Za-z]"), "letters_marks": regex.compile(r"[\p{L}\p{M}]")}
_GRAPHEME = regex.compile(r"\X")


@dataclass(frozen=True)
class Verdict:
    keep: bool
    failed: tuple[str, ...]


@dataclass(frozen=True)
class LangProfile:
    name: str
    stop_words: frozenset[str]
    terminal_punct: tuple[str, ...]
    word_length: Literal["codepoints", "graphemes"]
    alpha_word: Literal["ascii_alpha", "letters_marks"]


ENGLISH = LangProfile(
    "en",
    frozenset({"the", "be", "to", "of", "and", "that", "have", "with"}),
    (".", "!", "?", '"'),
    "codepoints",
    "ascii_alpha",
)


def script_aware(lang: str, stop_words: Iterable[str]) -> LangProfile:
    """The profile for ``lang``: its own stop words, Indic and Arabic sentence ends, grapheme lengths, any letter."""
    stops = frozenset(normalise(word) for word in stop_words)
    if len(stops) < THRESHOLDS["min_stop_words"]:
        raise ValueError(f"{lang}: {len(stops)} stop words; every document would fail the stop-word rule")
    return LangProfile(lang, stops, (".", "!", "?", '"', "।", "॥", "۔", "؟"), "graphemes", "letters_marks")


def derive_stop_words(texts: Iterable[str], k: int = 8) -> list[str]:
    """The ``k`` most frequent NFC, lower-cased whitespace words; ties go alphabetically."""
    counts = Counter()
    for text in texts:
        counts.update(normalise(text).split())
    return sorted(counts, key=lambda word: (-counts[word], word))[:k]


def _verdict(failed: list[str]) -> Verdict:
    return Verdict(not failed, tuple(failed))


def gopher_quality(text: str, profile: LangProfile = ENGLISH) -> Verdict:
    words = text.split()
    if not words:
        return Verdict(False, ("min_words",))
    t, n = THRESHOLDS, len(words)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if profile.word_length == "graphemes":
        length = sum(len(_GRAPHEME.findall(word)) for word in words)
    else:
        length = sum(map(len, words))
    alpha = _ALPHA[profile.alpha_word]
    checks = {
        "min_words": n < t["min_words"],
        "max_words": n > t["max_words"],
        "mean_word_length": not t["min_mean_word_length"] <= length / n <= t["max_mean_word_length"],
        "symbol_word_ratio": sum(text.count(symbol) for symbol in t["symbols"]) / n > t["max_symbol_word_ratio"],
        "bullet_lines": sum(line.startswith(t["bullets"]) for line in lines) / len(lines) > t["max_bullet_lines"],
        "ellipsis_lines": sum(line.endswith(("...", "…")) for line in lines) / len(lines) > t["max_ellipsis_lines"],
        "alpha_words": sum(bool(alpha.search(word)) for word in words) / n < t["min_alpha_words"],
        "stop_words": len(profile.stop_words.intersection(map(normalise, words))) < t["min_stop_words"],
    }
    return _verdict([rule for rule, failed in checks.items() if failed])


def _duplicates(parts: list[str]) -> tuple[int, int]:
    """How many parts repeat an earlier one, and their characters."""
    seen, count, chars = set(), 0, 0
    for part in parts:
        if part in seen:
            count += 1
            chars += len(part)
        else:
            seen.add(part)
    return count, chars


def _ngrams(words: list[str], n: int) -> Iterable[str]:
    return (" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def _duplicated_ngram_chars(words: list[str], n: int) -> int:
    """Characters of the n-grams seen before; a repeat is stepped over whole, so none is counted twice."""
    seen, chars, i = set(), 0, 0
    while i <= len(words) - n:
        gram = " ".join(words[i : i + n])
        if gram in seen:
            chars += len(gram)
            i += n
        else:
            seen.add(gram)
            i += 1
    return chars


def gopher_repetition(text: str, profile: LangProfile = ENGLISH) -> Verdict:
    """``profile`` changes nothing here: both variants split on whitespace and the rules need no language."""
    words = text.split()
    if not words:
        return Verdict(True, ())
    t, size, stripped, failed = THRESHOLDS, len(text), text.strip(), []
    for unit, label, separator in (("line", "line", r"\n+"), ("para", "paragraph", r"\n{2,}")):
        parts = regex.split(separator, stripped)
        count, chars = _duplicates(parts)
        if count / len(parts) > t[f"max_dup_{unit}_frac"]:
            failed.append(f"dup_{unit}_frac")
        if chars / size > t[f"max_dup_{unit}_char_frac"]:
            failed.append(f"dup_{unit}_char_frac")
    for n, limit in t["top_ngrams"]:
        if len(words) < n:
            continue
        gram, count = Counter(_ngrams(words, n)).most_common(1)[0]
        if count > 1 and len(gram) * count / size > limit:
            failed.append(f"top_{n}gram")
    for n, limit in t["dup_ngrams"]:
        if _duplicated_ngram_chars(words, n) / size > limit:
            failed.append(f"dup_{n}gram")
    return _verdict(failed)


def _count_sentences(line: str, profile: LangProfile) -> int:
    """Runs of terminal punctuation before a space or the line's end; a bare closing quote counts only at the end."""
    marks = "".join(regex.escape(mark) for mark in profile.terminal_punct if mark != '"')
    return len(regex.findall(rf'(?:[{marks}]+"*|"+$)(?=\s|$)', line))


def c4_quality(text: str, profile: LangProfile = ENGLISH) -> Verdict:
    t = THRESHOLDS
    lowered = text.lower()
    failed = [rule for rule, phrase in t["c4_document_phrases"] if phrase in lowered]
    if any(len(word) > t["c4_max_word_chars"] for word in text.split()):
        failed.append("max_word_length")
    sentences = 0
    for line in text.split("\n"):
        line = line.strip()
        if (
            line.endswith(profile.terminal_punct)
            and len(line.split()) >= t["c4_min_words_per_line"]
            and not any(phrase in line.lower() for phrase in t["c4_line_phrases"])
        ):
            sentences += _count_sentences(line, profile)
    if sentences < t["c4_min_sentences"]:
        failed.append("min_sentences")
    return _verdict(failed)

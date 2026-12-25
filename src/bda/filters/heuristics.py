"""The Gopher and C4 heuristic filters, re-implemented, with English-original and script-aware profiles.

Sources:

- Gopher quality and repetition: Rae et al. 2021, "Scaling Language Models: Methods, Analysis & Insights from
  Training Gopher", App. A.1.1.
- C4: Raffel et al. 2020, "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
  section 2.2.
- Thresholds and counting rules follow datatrove 0.11.0 (Apache-2.0, huggingface/datatrove, tag v0.11.0, commit
  9c0691e8a4f7f394046075fcb287875725cd6580). The line numbers below are in that commit's ``src/datatrove/``:
  ``pipeline/filters/gopher_quality_filter.py`` (GQ), ``pipeline/filters/gopher_repetition_filter.py`` (GR),
  ``pipeline/filters/c4_filters.py`` (C4) and ``utils/text.py`` (T).

Gopher quality (GQ:18-26 defaults, GQ:10 stop words): a word count and a mean word length, in code points, over the
tokens that are not all punctuation (GQ:75-89); "#" and ellipses each against all tokens (GQ:92-95); lines, blank
ones included, that start with "•" or "-", or end in an ellipsis (GQ:99-111); tokens with any ``str.isalpha``
character, so any script (GQ:117); distinct stop words, matched case-sensitively (GQ:122).

Gopher repetition (GR:78-83 defaults): the empty string is dropped (GR:112-113); paragraphs come from the stripped
text and lines from the unstripped one (GR:106-107, 115, 122); a duplicate is each copy after the first (GR:35-46);
the top n-gram counts even if it occurs once (GR:49-54, 131-137); duplicated n-grams are joined without spaces and
stepped over whole (GR:57-70).

C4 (C4:66-68 defaults), line by line (C4:89-129): a line with a word over 1,000 characters is dropped; citation marks
are removed (C4:14); it must end in terminal punctuation but not "..." and have 3 words (C4:15-16, 106-112); then
"lorem ipsum" drops the document, "javascript" the line, "{" the document and a policy phrase the line
(C4:17-24, 115-127). A document needs 5 sentences (C4:132).

C4 has two presets, ``c4_config``. "c4-default" is the above. "fineweb" turns the terminal punctuation rule off,
"..." included, as datatrove's FineWeb example does (``examples/fineweb.py`` lines 56-59 in the same commit:
``C4QualityFilter(filter_no_terminal_punct=False)``). It names C4's arguments only, not FineWeb's whole pipeline.

E5's "English original" is datatrove itself (``bda.filters.datatrove_ref``). This module is the base of the
script-aware variant; its ``ENGLISH`` profile exists to check the rules against datatrove.

Where this is not datatrove:

- A word is a whitespace token. datatrove tokenises with spaCy (blank "en"), which makes punctuation marks tokens of
  their own. Here they stay attached: a word followed by a comma does not match a stop word, mean word length includes
  them, and the "#", ellipsis and alpha ratios have fewer tokens under them.
- "All punctuation" means all characters in Unicode categories P or S, not datatrove's own list (T:13-18, 181), which
  lacks the bullet sign among others.
- C4's bad-words filter is a separate datatrove step and is left out (English only).
- Every failed rule is reported, in datatrove's order; datatrove stops at the first.

C4 sentences are not a difference: both profiles count them with the sentencizer datatrove uses for "eng", a blank
spaCy English pipeline with the rule-based ``sentencizer`` (``utils/word_tokenizers.py``), so both variants and
datatrove agree line by line, whatever the script. This needs the ``filters`` extra (spaCy).

The script-aware variant is this project's. Its stop words are words with at least one letter, looked up after NFC,
lower-casing and stripping punctuation from both ends of each token, so that "है।" is "है"; zero-width characters
beside that punctuation go with it, except a joiner that follows a virama. That stripping is a
tokenizer difference from datatrove, not a script rule: E5 reports the ``ENGLISH`` profile as its own column to keep
the two apart. It also takes letters and marks as alphabetic, and lines ending in the danda or the Arabic marks.
Word length and all bounds are the same.
"""

import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache, lru_cache
from typing import Literal

import regex

from bda.audit.text import normalise

THRESHOLDS: dict[str, float | int | tuple] = {
    "min_words": 50,
    "max_words": 100_000,
    "min_mean_word_length": 3,
    "max_mean_word_length": 10,
    "max_symbol_word_ratio": 0.1,
    "symbols": (("#",), ("...", "…")),  # each group has its own ratio
    "bullets": ("•", "-"),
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
    "c4_line_phrases": ("javascript",),
    "c4_policy_phrases": (
        "terms of use",
        "privacy policy",
        "cookie policy",
        "uses cookies",
        "use of cookies",
        "use cookies",
    ),
}

# preset name -> the arguments that datatrove's C4QualityFilter takes beyond its defaults
C4_CONFIGS: dict[str, dict[str, bool]] = {"c4-default": {}, "fineweb": {"filter_no_terminal_punct": False}}

_ALPHA = {"isalpha": lambda word: any(map(str.isalpha, word)), "letters_marks": regex.compile(r"[\p{L}\p{M}]").search}
_NOT_PUNCTUATION = regex.compile(r"[^\p{P}\p{S}]")
_CITATION = regex.compile(r"\[\d*\]|\[edit\]|\[citation needed\]")
ZWSP, ZWNJ, ZWJ = "\u200b", "\u200c", "\u200d"
# a run at either end of a token of punctuation, symbols and zero-width characters
_EDGE_RUN = regex.compile(rf"^[\p{{P}}\p{{S}}{ZWSP}{ZWNJ}{ZWJ}]+|[\p{{P}}\p{{S}}{ZWSP}{ZWNJ}{ZWJ}]+$")
_PUNCTUATION = regex.compile(r"[\p{P}\p{S}]")
_LETTER = regex.compile(r"\p{L}")


@dataclass(frozen=True)
class Verdict:
    keep: bool
    failed: tuple[str, ...]
    # C4 only, for a document it keeps: the lines it retains, joined. Retention by lines or characters comes from this.
    kept_text: str | None = field(default=None, compare=False)
    c4_config: str | None = field(default=None, compare=False)  # the C4 preset of the run that gave this verdict


@dataclass(frozen=True)
class LangProfile:
    name: str
    stop_words: frozenset[str]
    terminal_punct: tuple[str, ...]
    alpha_word: Literal["isalpha", "letters_marks"]
    clean_tokens: bool  # look a token up in stop_words NFC, lower-cased and without punctuation at its ends


ENGLISH = LangProfile(
    "en",
    frozenset({"the", "be", "to", "of", "and", "that", "have", "with"}),
    (".", "!", "?", '"', "'"),
    "isalpha",
    False,
)


def _is_virama(char: str) -> bool:
    return unicodedata.category(char) == "Mn" and unicodedata.combining(char) == 9


def _strip_edge(match: regex.Match) -> str:
    """What stays of a run at a token's end: all of it if it has no punctuation; else nothing, but for a ZWNJ or ZWJ
    that directly follows a virama, which belongs to the letter (Malayalam old-style chillu, half forms)."""
    run, start = match[0], match.start()
    if not _PUNCTUATION.search(run):
        return run
    return run[0] if run[0] in (ZWNJ, ZWJ) and start and _is_virama(match.string[start - 1]) else ""


def _stop_token(word: str) -> str:
    """The word as a stop word is matched: NFC, lower case, no punctuation at its ends and no zero-width character left
    beside it; "" if it has no letter."""
    token = _EDGE_RUN.sub(_strip_edge, normalise(word))
    return token if _LETTER.search(token) else ""


def script_aware(lang: str, stop_words: Iterable[str]) -> LangProfile:
    """The profile for ``lang``: its own stop words, Indic and Arabic sentence ends, any letter or mark."""
    stops = frozenset(map(_stop_token, stop_words)) - {""}
    if len(stops) < THRESHOLDS["min_stop_words"]:
        raise ValueError(f"{lang}: {len(stops)} stop words; every document would fail the stop-word rule")
    return LangProfile(lang, stops, (*ENGLISH.terminal_punct, "।", "॥", "۔", "؟"), "letters_marks", True)


def derive_stop_words(texts: Iterable[str], k: int = 8) -> list[str]:
    """The ``k`` most frequent whitespace words that have a letter, as ``_stop_token`` reads them; ties go
    alphabetically."""
    counts = Counter()
    for text in texts:
        counts.update(token for token in map(_stop_token, text.split()) if token)
    return sorted(counts, key=lambda word: (-counts[word], word))[:k]


def _verdict(failed: list[str]) -> Verdict:
    return Verdict(not failed, tuple(failed))


def gopher_quality(text: str, profile: LangProfile = ENGLISH) -> Verdict:
    words = text.split()
    real_words = [word for word in words if _NOT_PUNCTUATION.search(word)]
    if not real_words:
        return Verdict(False, ("min_words",))
    t, n = THRESHOLDS, len(words)
    lines = text.splitlines()
    mean_length = sum(map(len, real_words)) / len(real_words)
    is_alpha = _ALPHA[profile.alpha_word]
    looked_up = map(_stop_token, words) if profile.clean_tokens else words
    checks = {
        "min_words": len(real_words) < t["min_words"],
        "max_words": len(real_words) > t["max_words"],
        "mean_word_length": not t["min_mean_word_length"] <= mean_length <= t["max_mean_word_length"],
        "symbol_word_ratio": any(
            sum(map(text.count, group)) / n > t["max_symbol_word_ratio"] for group in t["symbols"]
        ),
        "bullet_lines": sum(line.lstrip().startswith(t["bullets"]) for line in lines) / len(lines)
        > t["max_bullet_lines"],
        "ellipsis_lines": sum(line.rstrip().endswith(("...", "…")) for line in lines) / len(lines)
        > t["max_ellipsis_lines"],
        "alpha_words": sum(bool(is_alpha(word)) for word in words) / n < t["min_alpha_words"],
        "stop_words": len(profile.stop_words.intersection(looked_up)) < t["min_stop_words"],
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


def _duplicated_ngram_chars(words: list[str], n: int) -> int:
    """Characters of the n-grams seen before; a repeat is stepped over whole, so none is counted twice."""
    seen, chars, i = set(), 0, 0
    while i <= len(words) - n:
        gram = "".join(words[i : i + n])
        if gram in seen:
            chars += len(gram)
            i += n
        else:
            seen.add(gram)
            i += 1
    return chars


def gopher_repetition(text: str, profile: LangProfile = ENGLISH) -> Verdict:
    """``profile`` changes nothing here: both variants split on whitespace and the rules need no language."""
    if not text:
        return Verdict(False, ("empty",))
    t, size, words, failed = THRESHOLDS, len(text), text.split(), []
    paragraphs, lines = regex.split(r"\n{2,}", text.strip()), regex.split(r"\n+", text)
    for unit, parts in (("para", paragraphs), ("line", lines)):  # datatrove's order
        count, chars = _duplicates(parts)
        if count / len(parts) > t[f"max_dup_{unit}_frac"]:
            failed.append(f"dup_{unit}_frac")
        if chars / size > t[f"max_dup_{unit}_char_frac"]:
            failed.append(f"dup_{unit}_char_frac")
    for n, limit in t["top_ngrams"]:
        if len(words) < n:
            continue
        gram, count = Counter(" ".join(words[i : i + n]) for i in range(len(words) - n + 1)).most_common(1)[0]
        if len(gram) * count / size > limit:
            failed.append(f"top_{n}gram")
    for n, limit in t["dup_ngrams"]:
        if _duplicated_ngram_chars(words, n) / size > limit:
            failed.append(f"dup_{n}gram")
    return _verdict(failed)


@cache
def _sentencizer():
    """datatrove's English sentence splitter: a blank spaCy pipeline and the rule-based sentencizer."""
    import spacy  # the ``filters`` extra

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


@lru_cache(maxsize=1 << 16)  # the variants and C4 presets read the same lines
def _count_sentences(line: str) -> int:
    """How many sentences a line of text holds, as datatrove's ``split_into_sentences`` counts them."""
    nlp = _sentencizer()
    nlp.max_length = max(nlp.max_length, len(line) + 10)
    with nlp.memory_zone():
        try:
            doc = nlp(line)
        except Exception:
            if "IS_ALPHA" not in line:  # datatrove's workaround for a string that breaks spaCy
                raise
            doc = nlp(line.replace("IS_ALPHA", ""))
        return max(1, sum(1 for _ in doc.sents))


def c4_args(c4_config: str) -> dict[str, bool]:
    if c4_config not in C4_CONFIGS:
        raise ValueError(f"unknown c4_config {c4_config!r}: one of {', '.join(C4_CONFIGS)}")
    return C4_CONFIGS[c4_config]


def c4_quality(text: str, profile: LangProfile = ENGLISH, c4_config: str = "c4-default") -> Verdict:
    t = THRESHOLDS
    needs_punct = c4_args(c4_config).get("filter_no_terminal_punct", True)
    sentences, dropped, kept = 0, {}, []  # dropped: the document rules hit, in the order met
    for line in text.splitlines():
        line = line.strip()
        words = line.split()
        if any(len(word) > t["c4_max_word_chars"] for word in words):
            continue
        line = _CITATION.sub("", line)
        if needs_punct and (not line.endswith(profile.terminal_punct) or line.endswith("...")):
            continue
        if len(words) < t["c4_min_words_per_line"]:
            continue
        lowered = line.lower()
        if "lorem ipsum" in lowered:
            dropped["lorem_ipsum"] = None
        elif any(phrase in lowered for phrase in t["c4_line_phrases"]):
            continue
        elif "{" in line:
            dropped["curly_bracket"] = None
        elif not any(phrase in lowered for phrase in t["c4_policy_phrases"]):
            sentences += _count_sentences(line)
            kept.append(line)
    failed = list(dropped)
    if sentences < t["c4_min_sentences"]:
        failed.append("min_sentences")
    return Verdict(not failed, tuple(failed), None if failed else "\n".join(kept).strip(), c4_config)

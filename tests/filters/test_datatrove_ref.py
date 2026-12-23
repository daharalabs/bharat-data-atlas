"""datatrove itself as E5's "English original", and how our re-implementation compares. Fixture text is written here."""

import random

import pytest

pytest.importorskip("datatrove")
pytest.importorskip("spacy")

from datatrove.utils.word_tokenizers import WordTokenizer

from bda.filters.datatrove_ref import DATATROVE_VERSION, FILTERS, datatrove_verdicts
from bda.filters.heuristics import (
    ENGLISH,
    Verdict,
    _count_sentences,
    c4_quality,
    gopher_quality,
    gopher_repetition,
)

OURS = {"gopher_quality": gopher_quality, "gopher_repetition": gopher_repetition, "c4_quality": c4_quality}
# datatrove's reason for a drop -> our name for the same rule
RULES = {
    "gopher_short_doc": "min_words",
    "gopher_long_doc": "max_words",
    "gopher_below_avg_threshold": "mean_word_length",
    "gopher_above_avg_threshold": "mean_word_length",
    "gopher_too_many_hashes": "symbol_word_ratio",
    "gopher_too_many_ellipsis": "symbol_word_ratio",
    "gopher_too_many_bullets": "bullet_lines",
    "gopher_too_many_end_ellipsis": "ellipsis_lines",
    "gopher_below_alpha_threshold": "alpha_words",
    "gopher_enough_stop_words": "stop_words",
    "empty": "empty",
    "dup_para_frac": "dup_para_frac",
    "dup_para_char_frac": "dup_para_char_frac",
    "dup_line_frac": "dup_line_frac",
    "dup_line_char_frac": "dup_line_char_frac",
    **{f"top_{n}_gram": f"top_{n}gram" for n in (2, 3, 4)},
    **{f"duplicated_{n}_n_grams": f"dup_{n}gram" for n in range(5, 11)},
    "lorem_ipsum": "lorem_ipsum",
    "curly_bracket": "curly_bracket",
    "too_few_sentences": "min_sentences",
}

GOOD = [
    "The farmers of the village leave for the fields before the sun is up.",
    "Children walk to school along the river and stop to watch the boats.",
    "In the monsoon the paths turn to mud, and that is part of the season.",
    "Every evening the lamps are lit and the smell of dinner fills the lanes.",
    "Visitors often say that they have never seen a quieter place than this.",
    "The old temple on the hill is open to anyone who cares to climb that far.",
    "Traders come to the market on Monday with baskets of fruit and spice.",
    'A teacher said, "We have more books than shelves," and laughed at that.',
    "Power cuts are common in May, but the wells have water to spare.",
    "Nobody remembers when the first bridge was built across the stream.[2]",
]
ODD = [
    "Please enable javascript to see the rest of this page.",
    "Read our privacy policy and the terms of use before you continue.",
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
    "function init() { return window.location; }",
    "- Home - About - Contact - Login",
    "• fast delivery • low prices • open all week",
    "Read more...",
    "And then they waited…",
    "# # # SALE # # # 50% OFF # # #",
    "2024 2025 2026 100 200 300 400 500",
    "Click here",
    "They call the place 'home'",
    "भारत एक विशाल देश है और यहाँ के लोग अनेक भाषाएँ बोलते हैं।",
    "আমাদের গ্রামের পাশে একটি ছোট নদী আছে।",
    "Yaar the match was so good, kya last over tha !",
    "antidisestablishmentarianism " * 4,
    "x" * 1001 + " is one very long word indeed.",
    "",
]


def _document(seed: int) -> str:
    """A mix of ordinary and awkward lines; the seed fixes it."""
    rng = random.Random(seed)
    lines = [rng.choice(GOOD) for _ in range(rng.randint(1, 14))]
    kind = seed % 5
    if kind == 1:
        lines += rng.sample(ODD, rng.randint(1, 4))
    elif kind == 2:  # one awkward line, often enough of it to tip a rule
        lines = lines[: rng.randint(0, 6)] + [rng.choice(ODD)] * rng.randint(2, 12)
    elif kind == 3:  # no repeats among the good lines, so more of these pass
        lines = rng.sample(GOOD, rng.randint(5, 10)) + rng.sample(ODD, rng.randint(0, 2))
    elif kind == 4:
        lines = rng.sample(ODD, rng.randint(3, 8))
    rng.shuffle(lines)
    return rng.choice(["\n", "\n\n", " "]).join(lines)


FIXTURES = [
    "\n".join(GOOD[:5]),
    "\n".join(GOOD),
    "\n".join(f"- {line}" for line in GOOD),
    "\n".join(f"{line}..." for line in GOOD),
    "\n".join(GOOD[:3] * 4),
    "\n\n".join(["\n".join(GOOD[:2])] * 3),
    "buy now " * 40,
    "the and " * 24,
    " ".join(["the", "and", "river", "boat"] * 25) + " …" * 12,
    "",
    "   \n\n  ",
]


def _boundaries() -> list[str]:
    """Sweeps across each limit, so that a threshold or a comparison off by one step changes some document.

    Each sweep keeps clear of the other limits, which would otherwise hide the one it is about.
    """
    long = [
        f"Boat {i} and the river meet field {i * 7} near the old stone bridge of village {i * 13}." for i in range(40)
    ]
    short = [f"Lamp {i}." for i in range(40)]
    docs = []
    for k in range(21):  # share of lines ending in an ellipsis, or starting with a bullet
        docs.append("\n".join(line[:-1] + "..." if i < k else line for i, line in enumerate(long[:20])))
        docs.append("\n".join("- " + line if i < k else line for i, line in enumerate(long[:20])))
    for k in range(2, 13):  # copies of a short, then of a long, line or paragraph among twenty
        for lines in (["The end."] * k + long[: 20 - k], [long[39]] * k + short[: 20 - k]):
            docs += ["\n".join(lines), "\n\n".join(lines)]
    for m in range(1, 30):  # characters in one repeated line, against more and more other text
        docs += ["\n".join([long[0], long[0], *long[1:m]]), "\n\n".join([long[0], long[0], *long[1:m]])]
    for n in (4, 5, 6):  # lines of three words, and of two
        docs += ["\n".join(f"Boats {i} sail." for i in range(n)), "\n".join(f"Boats sail{i}." for i in range(n))]
    for stops in ([], ["the"], ["the", "and"], ["the", "and", "of"]):
        docs.append(" ".join(stops + [f"river{i}" for i in range(60)]))
    for k in range(8, 30):  # numbers among 100 words; hashes and ellipses against 100 words
        docs.append(" ".join(["the", "and"] + [str(i) for i in range(k)] + [f"boat{i}" for i in range(98 - k)]))
    for k in range(8, 14):
        words = ["the", "and"] + [f"boat{i}" for i in range(98 - k)]
        docs.append(" ".join(words + ["#"] * k))
        docs.append(" ".join(words + ["..."] * k))
    for length in (2, 3, 10, 11):
        docs.append(" ".join(["the", "and"] + ["q" * length] * 3000))
    docs += [" ".join(["the", "and"] + [f"boat{i}" for i in range(n - 2)]) for n in (49, 50, 51)]
    docs += ["\n".join(GOOD[:n]) for n in (4, 5, 6)]
    for k in range(1, 9):  # a phrase of four, or of twelve, words said again among other words
        for size in (4, 12):
            phrase = " ".join(f"echo{i}" for i in range(size))
            docs.append(" ".join(f"{phrase} the and {' '.join(f'w{j}x{i}' for i in range(12))}" for j in range(k)))
    return docs


DOCS = FIXTURES + _boundaries() + [_document(seed) for seed in range(60)]


class Whitespace(WordTokenizer):
    """Our tokenisation and sentence count, handed to datatrove so that only the rules themselves can differ."""

    def word_tokenize(self, text):
        return text.split()

    def sent_tokenize(self, text):
        raise NotImplementedError

    def span_tokenize(self, text):
        return [(0, 0)] * _count_sentences(text, ENGLISH)


def test_pinned_version_and_filter_names():
    assert DATATROVE_VERSION == "0.11.0"
    assert FILTERS == tuple(OURS)


def test_verdicts_name_the_failing_rule():
    good, short, empty = datatrove_verdicts(["\n".join(GOOD), "Too short to keep.", ""])
    assert good == {name: Verdict(True, ()) for name in FILTERS}
    assert short["gopher_quality"] == Verdict(False, ("gopher_short_doc",))
    assert short["c4_quality"] == Verdict(False, ("too_few_sentences",))
    assert empty["gopher_repetition"] == Verdict(False, ("empty",))


def test_c4_rewrites_nothing_the_other_filters_see():
    # datatrove's C4 filter replaces doc.text with the lines it keeps; each filter must get the original
    text = "\n".join(["Home | Contact"] * 40 + GOOD[:5])
    together = next(iter(datatrove_verdicts([text])))
    assert together["c4_quality"].keep
    assert not together["gopher_repetition"].keep


@pytest.mark.parametrize("text", ["", " \n", " ".join(f"w{i}" for i in range(60_000)), "a" * 200_000])
def test_datatrove_never_raises_on_empty_or_huge(text):
    (verdicts,) = datatrove_verdicts([text])
    assert set(verdicts) == set(FILTERS)


def test_the_synthetic_documents_exercise_the_rules():
    """Agreement would mean little if every document passed, or all failed on the same rule."""
    fired, kept = set(), dict.fromkeys(FILTERS, 0)
    for text in DOCS:
        for name, check in OURS.items():
            verdict = check(text)
            fired.update(verdict.failed)
            kept[name] += verdict.keep
    assert all(10 <= n <= len(DOCS) - 10 for n in kept.values()), kept
    expected = {"min_words", "symbol_word_ratio", "bullet_lines", "ellipsis_lines", "alpha_words", "stop_words"}
    expected |= {"dup_line_frac", "dup_para_frac", "top_4gram", "dup_5gram", "empty"}
    expected |= {"lorem_ipsum", "curly_bracket", "min_sentences"}
    assert expected <= fired, expected - fired


def test_rules_agree_with_datatrove_given_the_same_tokens():
    for i, (text, theirs) in enumerate(zip(DOCS, datatrove_verdicts(DOCS, language=Whitespace()), strict=True)):
        for name, check in OURS.items():
            ours = check(text)
            assert ours.keep == theirs[name].keep, (i, name, ours.failed, theirs[name].failed, text)
            # datatrove stops at its first failing rule; we list them all, in its order. C4 is the exception: its two
            # document rules stop at whichever line comes first
            if not ours.keep:
                first = RULES[theirs[name].failed[0]]
                allowed = ours.failed if name == "c4_quality" else ours.failed[:1]
                assert first in allowed, (i, name, ours.failed, first, text)


def _compare(text, name):
    (theirs,) = datatrove_verdicts([text])
    return theirs[name], OURS[name](text)


def test_english_fixtures_agree_with_datatrove_proper():
    for text in FIXTURES[:8]:
        for name in FILTERS:
            theirs, ours = _compare(text, name)
            assert theirs.keep == ours.keep, (name, theirs, ours, text)


# The intended differences. All come from datatrove's spaCy tokens and sentences against our whitespace words and
# punctuation runs, except the last, which is which characters count as punctuation.


def test_difference_stop_word_followed_by_a_comma():
    theirs, ours = _compare("the, and, river boat " * 15, "gopher_quality")
    assert "gopher_enough_stop_words" not in theirs.failed
    assert "stop_words" in ours.failed


def test_difference_punctuation_tokens_count_against_alphabetic_words():
    theirs, ours = _compare(" ".join(["the, and, river, boat, field,"] * 12), "gopher_quality")
    assert theirs == Verdict(False, ("gopher_below_alpha_threshold",))
    assert ours.failed == ("stop_words",)


def test_difference_abbreviations_are_not_sentence_ends():
    theirs, ours = _compare("We met Mr. Rao and Dr. Das near St. Mary road.\nThen we left for home.", "c4_quality")
    assert theirs == Verdict(False, ("too_few_sentences",))
    assert ours == Verdict(True, ())


def test_difference_bullet_sign_is_a_word_to_datatrove():
    text = "the and river boat " * 12 + "• •"
    assert len(text.split()) == 50
    theirs, ours = _compare(text, "gopher_quality")
    assert "gopher_short_doc" not in theirs.failed
    assert "min_words" in ours.failed


def test_difference_punctuation_tokens_shorten_ngrams():
    phrase = "extraordinarily, internationally, responsibilities, characteristically,"
    theirs, ours = _compare(f"{phrase} " + " ".join(f"word{i}" for i in range(45)), "gopher_repetition")
    assert theirs == Verdict(True, ())
    assert ours == Verdict(False, ("top_4gram",))


def test_original_drops_danda_text():
    # no danda in datatrove's terminal punctuation or stop words in its list: the "English original" on Hindi
    hindi = "\n".join(["भारत एक विशाल देश है और यहाँ के लोग अनेक भाषाएँ बोलते हैं।"] * 6)
    (verdicts,) = datatrove_verdicts([hindi])
    assert verdicts["c4_quality"] == Verdict(False, ("too_few_sentences",))
    assert verdicts["gopher_quality"] == Verdict(False, ("gopher_enough_stop_words",))

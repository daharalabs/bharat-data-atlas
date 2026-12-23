"""datatrove itself as E5's "English original", and how our re-implementation compares. Fixture text is written here."""

import random

import pytest

pytest.importorskip("datatrove")
pytest.importorskip("spacy")

from datatrove.utils.text import split_into_sentences
from datatrove.utils.word_tokenizers import SpaCyTokenizer

from bda.filters.datatrove_ref import DATATROVE_VERSION, FILTERS, datatrove_verdicts
from bda.filters.heuristics import (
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

# language -> (subjects, times, places, predicates, full stop, question mark)
INDIC = {
    "hi": (
        ["किसान", "बच्चा", "दुकानदार", "शिक्षक"],
        ["रोज़", "आज", "अब", "सुबह"],
        ["खेत में", "गाँव में", "बाज़ार में", "नदी पर"],
        ["काम करता है", "खेलता रहता है", "गाना गाता है", "पानी भरता है"],
        "।",
        "?",
    ),
    "bn": (
        ["কৃষক", "ছেলেটি", "দোকানদার", "শিক্ষক"],
        ["রোজ", "আজ", "এখন", "সকালে"],
        ["মাঠে", "গ্রামে", "বাজারে", "নদীতে"],
        ["কাজ করে", "খেলা করে", "গান গায়", "জল ভরে"],
        "।",
        "?",
    ),
    "ur": (
        ["کسان", "بچہ", "دکاندار", "استاد"],
        ["روز", "آج", "اب", "صبح"],
        ["کھیت میں", "گاؤں میں", "بازار میں", "دریا پر"],
        ["کام کرتا ہے", "کھیلتا رہتا ہے", "گانا گاتا ہے", "پانی بھرتا ہے"],
        "۔",
        "؟",
    ),
}


# sentences that share little, so that a document of them passes the repetition filter
PROSE = {
    "hi": [
        "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं",
        "गाँव के किसान सुबह जल्दी उठकर खेत जाते हैं",
        "बच्चे स्कूल से लौटकर दोस्तों के साथ मैदान में खेलते हैं",
        "बारिश के मौसम में नदियाँ पानी से भर जाती हैं",
        "त्योहार की रात घरों को दीयों से सजाया जाता है",
        "पुस्तकालय में बैठकर पढ़ने से ज्ञान बढ़ता रहता है",
        "माँ ने रसोई में गरम रोटी और दाल बनाई",
        "शाम होते ही बाज़ार की दुकानें रोशनी से चमक उठती हैं",
        "पहाड़ पर बना पुराना मंदिर दूर से दिखाई देता है",
        "सर्दियों की धूप आँगन में देर तक ठहरती नहीं",
    ],
    "bn": [
        "আমাদের গ্রামের পাশে একটি ছোট নদী বয়ে চলে",
        "সকালে কৃষকেরা লাঙল নিয়ে মাঠের দিকে রওনা দেয়",
        "বিকেলে ছেলেমেয়েরা স্কুল থেকে ফিরে খেলতে বেরোয়",
        "বর্ষাকালে চারদিক সবুজ হয়ে ওঠে আর পুকুর ভরে যায়",
        "সন্ধ্যা নামলে সবাই নিজের ঘরে ফিরে আসে",
        "রাতে পরিষ্কার আকাশে অসংখ্য তারা দেখা যায়",
        "বাজারে টাটকা শাকসবজি আর মাছ পাওয়া যায়",
        "গ্রন্থাগারে বসে বই পড়তে অনেকেই ভালোবাসে",
        "মা রান্নাঘরে গরম ভাত ও ডাল রেঁধেছেন",
        "শীতের রোদ উঠোনে বেশিক্ষণ থাকে না",
    ],
    "ur": [
        "ہمارے گاؤں کے پاس ایک چھوٹی ندی بہتی ہے",
        "کسان صبح سویرے کھیتوں کی طرف روانہ ہوتے ہیں",
        "بچے اسکول سے لوٹ کر میدان میں کھیلتے نظر آتے ہیں",
        "برسات کے موسم میں ہر طرف سبزہ پھیل جاتا ہے",
        "شام ہوتے ہی لوگ اپنے گھروں کو واپس آنے لگتے ہیں",
        "رات کو آسمان پر بے شمار ستارے چمکتے دکھائی دیتے ہیں",
        "بازار میں تازہ پھل اور سبزیاں آسانی سے مل جاتی ہیں",
        "کتب خانے میں بیٹھ کر مطالعہ کرنا سب کو اچھا لگتا ہے",
        "ماں نے باورچی خانے میں گرم روٹی اور دال پکائی",
        "تہوار کی رات گلیاں روشنیوں سے جگمگا اٹھتی ہیں",
    ],
}


def _sentences(lang: str) -> list[str]:
    subjects, times, places, predicates, _, _ = INDIC[lang]
    sentences = [f"{a} {t} {b} {c}" for c in predicates for b in places for t in times for a in subjects]
    random.Random(lang).shuffle(sentences)  # so that neighbours seldom share a phrase
    return sentences


def _indic(lang: str) -> list[str]:
    """Sweeps in one language: how lines end, how many sentences they hold, repeats, and English words mixed in."""
    stop, ask = INDIC[lang][4:]
    s = _sentences(lang)
    docs = []
    for n in (3, 4, 5, 6, 12, 16, 40):  # short ones repeat themselves by datatrove's n-gram rules, long ones not
        for mark in (stop, ask, "!"):
            docs.append("\n".join(x + mark for x in s[:n]))
        docs.append("\n".join(f"{x} and the {y}!" for x, y in zip(s[:n], s[n : 2 * n])))  # code-mixed
    for n in (2, 3, 4):  # two and three sentences a line: 4 to 12 sentences on a few lines
        docs.append("\n".join(f"{x}{stop} {y}!" for x, y in zip(s[:n], s[n : 2 * n])))
        docs.append("\n".join(f"{x}{ask} {y}{stop} {x} {y}?" for x, y in zip(s[:n], s[n : 2 * n])))
    for k in (2, 6, 9):  # one line said k times
        docs.append("\n".join([f"{s[0]} and the {s[1]}!"] * k + [f"{x} and the {x}!" for x in s[2 : 14 - k]]))
    docs.append(" ".join(x + stop for x in s[:14]) + " and the end!")
    prose = PROSE[lang]
    docs += ["\n".join(x + mark for x in prose) for mark in (stop, ask, "!")]
    docs.append("\n".join(f"{x} and the rest!" if i % 4 == 0 else x + "!" for i, x in enumerate(prose)))
    return docs


INDIC_DOCS = {lang: _indic(lang) for lang in INDIC}
INDIC_DOCS["mixed"] = (
    [
        "\n".join([*GOOD[:n], *(x + INDIC[lang][4] for x in _sentences(lang)[:m])])
        for n in (0, 4, 5, 8)
        for m in (2, 12)
        for lang in INDIC
    ]
    + ["\n".join(_sentences(lang)[i] + INDIC[lang][5] for i in range(5) for lang in INDIC)]
    + DOCS[1:3]
)
ALL_DOCS = DOCS + [text for docs in INDIC_DOCS.values() for text in docs]


class Whitespace(SpaCyTokenizer):
    """datatrove's own English tokenizer with one thing replaced: words are ours, split on whitespace.

    Gopher quality and repetition are compared with this, so that only the rules can differ. The sentences C4 counts are
    still spaCy's: nothing of ours is injected into them, and C4 does not use word tokens at all.
    """

    def __init__(self):
        super().__init__("en")

    def word_tokenize(self, text):
        return text.split()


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


@pytest.mark.parametrize("group", ["hi", "bn", "ur", "mixed"])
def test_indic_documents_both_pass_and_fail_every_datatrove_filter(group):
    verdicts = datatrove_verdicts(INDIC_DOCS[group])
    for name in FILTERS:
        assert {row[name].keep for row in verdicts} == {True, False}, name


@pytest.mark.parametrize("c4_config", ["c4-default", "fineweb"])
def test_rules_agree_with_datatrove_given_the_same_words(c4_config):
    theirs = datatrove_verdicts(ALL_DOCS, language=Whitespace(), c4_config=c4_config)
    as_is = datatrove_verdicts(ALL_DOCS, c4_config=c4_config)
    for i, (text, row, default) in enumerate(zip(ALL_DOCS, theirs, as_is, strict=True)):
        for name, check in OURS.items():
            ours = check(text, c4_config=c4_config) if name == "c4_quality" else check(text)
            reference = default[name] if name == "c4_quality" else row[name]  # C4: datatrove exactly as it ships
            assert ours.keep == reference.keep, (i, name, ours.failed, reference.failed, text)
            if not ours.keep:  # datatrove stops at its first failing rule; we list them all, in its order
                assert ours.failed[0] == RULES[reference.failed[0]], (i, name, ours.failed, reference.failed, text)
            assert ours.kept_text == reference.kept_text, (i, name, text)


def test_sentence_counts_agree_with_spacy_line_by_line():
    lines = {line.strip() for text in ALL_DOCS for line in text.splitlines()}
    counted = [line for line in lines if len(line.split()) >= 3]  # the fineweb preset counts unpunctuated lines too
    assert len(counted) > 200
    assert any(not line.endswith(("!", "?", ".", '"', "'")) for line in counted)
    assert any("।" in line for line in counted) and any("۔" in line for line in counted)
    assert any("؟ " in line for line in counted)
    wrong = {line: (_count_sentences(line), len(split_into_sentences(line))) for line in counted}
    assert not {line: pair for line, pair in wrong.items() if pair[0] != pair[1]}


# Lines on which a punctuation-run counter and spaCy disagree. Ours now counts with datatrove's own sentencizer.
PROBES = [
    "He said \u201cstop.\u201d Then we left.",  # curly quotes
    "He asked, \u2018why?\u2019 Nobody answered.",
    "(This is true.) Another one follows.",  # parentheses
    "It works (see Fig. 2). We are done.",
    "We met Mr. Rao and Dr. Das near St. Mary road.",  # abbreviations
    "\u092f\u0939 \u0918\u0930 \u0939\u0948\u0964\u0935\u0939 \u0916\u0947\u0924 \u0939\u0948\u0964",  # danda with no space after it
    "\u092f\u0939 \u0918\u0930 \u0939\u0948\u0965 \u0935\u0939 \u0916\u0947\u0924 \u0939\u0948?",  # double danda stuck to a word
    "We waited for hours --",  # trailing dashes
    "Is it done? Yes. \u2014",
    "The path ends here. - - -",
    "He waited... and then he left.",
    "IS_ALPHA breaks spaCy. So we drop it.",
]


@pytest.mark.parametrize("line", PROBES)
def test_sentence_count_is_datatroves_on_probe_lines(line):
    assert _count_sentences(line) == len(split_into_sentences(line))


@pytest.mark.parametrize("c4_config", ["c4-default", "fineweb"])
def test_c4_agrees_with_datatrove_on_probe_lines(c4_config):
    docs = ["\n".join([line] * 2) for line in PROBES] + ["\n".join(PROBES)]
    for text, row in zip(docs, datatrove_verdicts(docs, c4_config=c4_config), strict=True):
        ours = c4_quality(text, c4_config=c4_config)
        theirs = row["c4_quality"]
        assert (ours.keep, ours.kept_text) == (theirs.keep, theirs.kept_text), text


def test_filters_can_be_chosen():
    (row,) = datatrove_verdicts(["\n".join(GOOD)], filters=("c4_quality",))
    assert list(row) == ["c4_quality"]


def _compare(text, name):
    (theirs,) = datatrove_verdicts([text])
    return theirs[name], OURS[name](text)


def test_english_fixtures_agree_with_datatrove_proper():
    for text in FIXTURES[:8]:
        for name in FILTERS:
            theirs, ours = _compare(text, name)
            assert theirs.keep == ours.keep, (name, theirs, ours, text)


# The intended differences. All come from datatrove's spaCy word tokens against our whitespace words, except the last,
# which is which characters count as punctuation. C4 sentences are spaCy's in both.


def test_difference_stop_word_followed_by_a_comma():
    theirs, ours = _compare("the, and, river boat " * 15, "gopher_quality")
    assert "gopher_enough_stop_words" not in theirs.failed
    assert "stop_words" in ours.failed


def test_difference_punctuation_tokens_count_against_alphabetic_words():
    theirs, ours = _compare(" ".join(["the, and, river, boat, field,"] * 12), "gopher_quality")
    assert theirs == Verdict(False, ("gopher_below_alpha_threshold",))
    assert ours.failed == ("stop_words",)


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


@pytest.mark.parametrize("mark", ["।", "۔", "؟"])
def test_original_removes_every_danda_and_urdu_line(mark):
    english = "\n".join(GOOD[:5])
    lang = "hi" if mark == "।" else "ur"
    indic = "\n".join(sentence + mark for sentence in _sentences(lang)[:12])
    mixed, alone = datatrove_verdicts([f"{indic}\n{english}\n{indic}", indic])
    # five English lines carry the document; every line in the other script is gone from what is retained
    assert mixed["c4_quality"].keep
    assert mixed["c4_quality"].kept_text == english
    assert c4_quality(f"{indic}\n{english}\n{indic}").kept_text == english
    # on its own, no line survives and the document is dropped
    assert alone["c4_quality"] == Verdict(False, ("too_few_sentences",))
    assert alone["c4_quality"].kept_text is None
    assert alone["gopher_quality"] == Verdict(False, ("gopher_enough_stop_words",))


def test_only_c4_returns_kept_text():
    (row,) = datatrove_verdicts(["\n\n".join(GOOD[:5]) + "[3]\nShort line."])
    assert row["c4_quality"].kept_text == "\n".join(GOOD[:5])  # blank lines, the citation and the short line are gone
    assert row["gopher_quality"].kept_text is None and row["gopher_repetition"].kept_text is None


@pytest.mark.parametrize("lang", ["hi", "bn", "ur"])
def test_default_c4_drops_indic_lines_and_fineweb_keeps_them(lang):
    stop = INDIC[lang][4]
    indic = "\n".join(sentence + stop for sentence in PROSE[lang])
    english = "\n".join(GOOD[:5])
    texts = [indic, f"{english}\n{indic}"]

    alone, mixed = datatrove_verdicts(texts)
    assert alone["c4_quality"] == Verdict(False, ("too_few_sentences",))
    assert mixed["c4_quality"].kept_text == english
    assert {verdict.c4_config for row in (alone, mixed) for verdict in row.values()} == {"c4-default"}

    alone, mixed = datatrove_verdicts(texts, c4_config="fineweb")
    assert alone["c4_quality"].kept_text == indic
    assert mixed["c4_quality"].kept_text == f"{english}\n{indic}"
    assert {verdict.c4_config for row in (alone, mixed) for verdict in row.values()} == {"fineweb"}


def test_unknown_c4_config_is_refused():
    with pytest.raises(ValueError, match="c4_config"):
        datatrove_verdicts(["some text"], c4_config="dolma")

"""Gopher and C4 heuristics. All fixture text is written here, never taken from FLORES or a benchmark."""

import unicodedata

import pytest

pytest.importorskip("spacy")  # C4 counts sentences with datatrove's spaCy sentencizer (the ``filters`` extra)

from bda.filters.heuristics import (
    ENGLISH,
    THRESHOLDS,
    Verdict,
    _stop_token,
    c4_quality,
    derive_stop_words,
    gopher_quality,
    gopher_repetition,
    script_aware,
)

HINDI_STOP = ["है", "के", "में", "की", "और", "से", "को", "का"]
HINDI = (
    "भारत एक विशाल देश है और यहाँ के लोग अनेक भाषाएँ बोलते हैं। हर राज्य में खान पान और पहनावे की अपनी परंपरा है। "
    "गाँव के किसान सुबह जल्दी उठकर खेत में काम करने जाते हैं। शहर के बच्चे स्कूल से लौटकर अपने दोस्तों के साथ मैदान "
    "में खेलते हैं। बारिश के मौसम में नदियाँ पानी से भर जाती हैं और धरती हरी हो जाती है। त्योहार के दिन घरों को दीयों "
    "से सजाया जाता है और मिठाई बाँटी जाती है। पुस्तकालय में बैठकर पढ़ने से ज्ञान बढ़ता है और मन को शांति मिलती है। "
    "सुबह की सैर से शरीर स्वस्थ रहता है और दिन भर काम में मन लगता है। माँ ने रसोई में गरम रोटी और दाल बनाई है।"
)
BENGALI = [
    "আমাদের গ্রামের পাশে একটি ছোট নদী আছে।",
    "সকালে কৃষকেরা মাঠে কাজ করতে যায়।",
    "বিকেলে ছেলেমেয়েরা মাঠে খেলা করে।",
    "বর্ষাকালে চারদিক সবুজ হয়ে ওঠে।",
    "সন্ধ্যায় সবাই ঘরে ফিরে আসে।",
    "রাতে আকাশে অনেক তারা দেখা যায়।",
]
ENGLISH_DOC = (
    "The farmers of the village leave for the fields before the sun is up.\n"
    "Children walk to school along the river and stop to watch the boats.\n"
    "In the monsoon the paths turn to mud, and that is part of the season.\n"
    "Every evening the lamps are lit and the smell of dinner fills the lanes.\n"
    "Visitors often say that they have never seen a quieter place than this."
)


def test_thresholds_match_datatrove():
    assert THRESHOLDS == {
        "min_words": 50,
        "max_words": 100_000,
        "min_mean_word_length": 3,
        "max_mean_word_length": 10,
        "max_symbol_word_ratio": 0.1,
        "symbols": (("#",), ("...", "…")),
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


def test_ordinary_english_document_passes_every_filter():
    assert gopher_quality(ENGLISH_DOC) == Verdict(True, ())
    assert gopher_repetition(ENGLISH_DOC) == Verdict(True, ())
    assert c4_quality(ENGLISH_DOC) == Verdict(True, ())


def test_stop_word_rule_drops_hindi_under_english():
    assert 100 <= len(HINDI.split()) <= 140
    assert "stop_words" in gopher_quality(HINDI, ENGLISH).failed
    assert "stop_words" not in gopher_quality(HINDI, script_aware("hi", HINDI_STOP)).failed


def test_hindi_is_kept_under_script_aware():
    assert gopher_quality(HINDI, script_aware("hi", HINDI_STOP)) == Verdict(True, ())


def test_bengali_is_kept_under_script_aware():
    text = "\n".join(BENGALI * 2)
    assert gopher_quality(text, script_aware("bn", ["আমাদের", "মাঠে"])) == Verdict(True, ())


def test_c4_danda_lines():
    text = "\n".join(BENGALI)
    assert c4_quality(text, ENGLISH) == Verdict(False, ("min_sentences",))
    assert c4_quality(text, script_aware("bn", ["আমাদের", "একটি"])) == Verdict(True, ())


def test_c4_counts_sentences_not_lines():
    profile = script_aware("bn", ["আমাদের", "একটি"])
    assert c4_quality(" ".join(BENGALI), profile).keep
    assert not c4_quality(" ".join(BENGALI[:4]), profile).keep


def test_c4_sentence_boundaries():
    # decimals are not boundaries, a closing quote after a full stop is one boundary, a bare closing quote ends a line
    four = 'Pi is about 3.14 in value. He said "go now." We then left. They called it "home"'
    assert c4_quality(four).failed == ("min_sentences",)
    assert c4_quality(four + "\nAnd that was that.").keep
    # an ellipsis is not a boundary; the danda and the Urdu marks are, in both variants, as they are to spaCy
    assert c4_quality("\n".join(["He waited... and then he left."] * 4)).failed == ("min_sentences",)
    assert c4_quality("\n".join(["क्या यह है। वह कौन है?"] * 3)).keep
    assert c4_quality("\n".join(["یہ گھر ہے۔ کیا وہ کھیت ہے؟ جی ہاں!"] * 2)).keep


def test_c4_returns_the_lines_it_keeps():
    text = "\n\n".join(ENGLISH_DOC.split("\n")) + "[1]\nShort line."
    assert c4_quality(text).kept_text == ENGLISH_DOC
    assert c4_quality("Short line.").kept_text is None
    assert gopher_quality(ENGLISH_DOC).kept_text is None


def test_c4_reports_the_first_document_rule_met_first():
    text = f"{ENGLISH_DOC}\nfunction () {{ return }}.\nLorem ipsum dolor sit."
    assert c4_quality(text).failed == ("curly_bracket", "lorem_ipsum")


def test_stop_words_are_only_words_with_a_letter():
    texts = ["। - है। है, के के (के) 2024 2024 2024 2024 ... । ।"]
    assert derive_stop_words(texts) == ["के", "है"]
    assert script_aware("hi", ["।", "-", "है।", "के"]).stop_words == frozenset({"है", "के"})
    with pytest.raises(ValueError, match="stop words"):
        script_aware("hi", ["।", "-", "है"])


def test_script_aware_stop_words_ignore_attached_punctuation():
    text = " ".join(["घर है। खेत के, नदी"] * 12)
    assert "stop_words" not in gopher_quality(text, script_aware("hi", ["है", "के"])).failed
    english = " ".join(["the, (and) river"] * 20)
    assert "stop_words" in gopher_quality(english, ENGLISH).failed
    assert "stop_words" not in gopher_quality(english, script_aware("en", ["the", "and"])).failed


def test_stop_token_edge_joiners():
    assert _stop_token("है\u200d।") == "है"
    assert _stop_token("है\u200c।") == "है"
    assert _stop_token("है\u200b।") == "है"
    assert _stop_token("है।\u200d") == "है"
    assert _stop_token("\u200c\"शब्द") == "शब्द"
    assert _stop_token("\"\u200dशब्द") == "शब्द"
    # a joiner after a virama belongs to the letter: an old-style chillu stays, and so does one inside a word
    assert _stop_token("അവന്\u200d,") == unicodedata.normalize("NFC", "അവന്\u200d")
    assert _stop_token("ক্\u200dষ") == unicodedata.normalize("NFC", "ক্\u200dষ")
    # no punctuation on that side, so nothing is removed
    assert _stop_token("है\u200d") == "है\u200d"
    assert _stop_token("\u200d।") == ""


@pytest.mark.parametrize(
    "bad",
    [
        "Please enable javascript to read this page.",
        "Read our privacy policy before you go.",
        "Short line.",
        "This line has no end",
        "This line only trails off...",
        "y" * 1001 + " is a long word.",
    ],
    ids=["javascript", "policy", "two-words", "no-punctuation", "ellipsis", "long-word"],
)
def test_c4_drops_lines(bad):
    lines = ENGLISH_DOC.split("\n")[:4]
    assert c4_quality("\n".join([*lines, bad])).failed == ("min_sentences",)
    # only the line goes: five good lines around it are still a document
    assert c4_quality(f"{ENGLISH_DOC}\n{bad}") == Verdict(True, ())


@pytest.mark.parametrize(
    "line",
    ["They call the place 'home'", "The river floods every year.[12]", "It was built long ago.[citation needed]"],
)
def test_c4_keeps_single_quote_and_cited_lines(line):
    assert c4_quality("\n".join([*ENGLISH_DOC.split("\n")[:4], line])) == Verdict(True, ())


@pytest.mark.parametrize(
    ("extra", "rule"),
    [("Lorem Ipsum dolor sit.", "lorem_ipsum"), ("function () { return }.", "curly_bracket")],
)
def test_c4_document_rules(extra, rule):
    assert c4_quality(f"{ENGLISH_DOC}\n{extra}").failed == (rule,)


@pytest.mark.parametrize("unseen", ["lorem ipsum", "{ a bare brace }", "Run this javascript { now }."])
def test_c4_document_rules_see_only_surviving_lines(unseen):
    assert c4_quality(f"{ENGLISH_DOC}\n{unseen}") == Verdict(True, ())


def test_word_length_is_code_points_in_both_variants():
    word = "വിദ്യാർത്ഥികളെ"  # 14 code points, 6 grapheme clusters
    assert len(word) == 14
    text = " ".join([word] * 60)
    for profile in (ENGLISH, script_aware("ml", ["ഒരു", "ഈ"])):
        assert "mean_word_length" in gopher_quality(text, profile).failed


def test_alpha_words_are_any_script_in_both_variants():
    profiles = (ENGLISH, script_aware("hi", HINDI_STOP))
    for profile in profiles:
        assert "alpha_words" not in gopher_quality(" ".join(["भारत"] * 60), profile).failed
        assert "alpha_words" in gopher_quality(" ".join(["2024"] * 60), profile).failed


def test_stop_words_are_case_sensitive_only_under_english():
    text = " ".join(["The", "And", "river"] * 20)
    assert "stop_words" in gopher_quality(text, ENGLISH).failed
    assert "stop_words" not in gopher_quality(text, script_aware("en", ["the", "and"])).failed


def test_punctuation_only_tokens_are_not_words():
    assert gopher_quality("the and " * 24 + "- " * 100).failed[0] == "min_words"
    assert "mean_word_length" not in gopher_quality("the and " * 30 + "| " * 60).failed
    assert gopher_quality("- - | ... ।") == Verdict(False, ("min_words",))


def test_hashes_and_ellipses_are_counted_apart():
    words = " ".join(["the", "and", "river", "boat"] * 25)
    assert "symbol_word_ratio" not in gopher_quality(words + " #" * 8 + " ..." * 8).failed
    assert "symbol_word_ratio" in gopher_quality(words + " …" * 12).failed


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        (ENGLISH_DOC + " #" * 8, "symbol_word_ratio"),
        ("\n".join(f"- {line}" for line in ENGLISH_DOC.split("\n")), "bullet_lines"),
        ("\n".join(f"{line}..." for line in ENGLISH_DOC.split("\n")), "ellipsis_lines"),
        (ENGLISH_DOC + " 2024" * 30, "alpha_words"),
    ],
)
def test_gopher_quality_line_and_word_rules(text, rule):
    assert rule in gopher_quality(text).failed


def test_only_two_bullet_marks_and_blank_lines_count():
    lines = ENGLISH_DOC.split("\n")
    assert "bullet_lines" not in gopher_quality("\n".join(f"* {line}" for line in lines)).failed
    assert "bullet_lines" not in gopher_quality("\n\n".join(f"• {line}" for line in lines)).failed


def test_word_count_bounds():
    assert gopher_quality("the and " * 24).failed == ("min_words",)
    assert "min_words" not in gopher_quality("the and " * 25).failed
    assert "max_words" in gopher_quality("the and " * 50_001).failed


def _ten_lines(copies):
    repeated = ["The same notice appears here again."] * copies
    return "\n".join(repeated + [f"Line number {i} says something else entirely." for i in range(10 - copies)])


def test_repetition_flags_duplicated_lines():
    """The plan's example, 4 identical lines of 10, is 3 copies after the first: 0.3, which is not above the limit.

    datatrove counts duplicates this way (gopher_repetition_filter.py:35-46), so the fixture that fails has 5.
    """
    assert "dup_line_frac" in gopher_repetition(_ten_lines(5)).failed
    assert "dup_line_frac" not in gopher_repetition(_ten_lines(4)).failed


def test_repetition_flags_paragraphs_and_ngrams():
    paragraph = "one two three four five six seven eight nine ten eleven twelve"
    failed = gopher_repetition("\n\n".join([paragraph] * 3)).failed
    assert set(failed) >= {"dup_line_frac", "dup_para_frac", "dup_line_char_frac", "dup_para_char_frac"}
    assert set(failed) >= {f"dup_{n}gram" for n in range(5, 11)}
    assert set(gopher_repetition("buy now " * 30).failed) >= {"top_2gram", "top_3gram", "top_4gram"}


def test_top_ngram_needs_no_repeat():
    # as datatrove: in a very short text the commonest n-gram is a large share even if it occurs once
    assert "top_4gram" in gopher_repetition("alpha beta gamma delta").failed


def test_repetition_drops_only_the_empty_string():
    assert gopher_repetition("") == Verdict(False, ("empty",))
    assert gopher_repetition("   \n") == Verdict(True, ())


def test_line_duplicates_include_the_blank_ends():
    # lines are split from the unstripped text, so a leading and a trailing newline give two equal empty lines
    assert "dup_line_frac" in gopher_repetition("\none two three\n").failed


def test_duplicated_ngram_characters_leave_out_spaces():
    # the repeat of "a b c d e" is 5 characters joined without spaces: 5 of 40 is under 0.15, with spaces 9 is over
    text = "a b c d e a b c d e " + "z" * 20
    assert len(text) == 40
    assert "dup_5gram" not in gopher_repetition(text).failed


@pytest.mark.parametrize(
    "text",
    ["", "   \n", " ".join(f"w{i}" for i in range(280_000)), "a" * 2_000_000],
    ids=["empty", "whitespace", "2MB-line", "2MB-word"],
)
def test_filters_never_raise_on_empty_or_huge(text):
    before = str(text)
    for profile in (ENGLISH, script_aware("hi", HINDI_STOP)):
        for check in (gopher_quality, gopher_repetition, c4_quality):
            assert isinstance(check(text, profile), Verdict)
    assert text == before
    if not text.strip():
        verdict = gopher_quality(text)
        assert not verdict.keep and "min_words" in verdict.failed


def test_derive_stop_words_deterministic():
    texts = ["Zed ant Zed bee", "ant cat é e\u0301"]
    # counts: ant 2, zed 2, é 2 (NFC joins the two spellings), bee 1, cat 1; ties go alphabetically
    assert derive_stop_words(texts, k=4) == ["ant", "zed", "é", "bee"]
    assert derive_stop_words(reversed(texts), k=4) == derive_stop_words(texts, k=4)


def test_script_aware_normalises_stop_words_and_refuses_too_few():
    assert script_aware("fr", ["É", "de"]).stop_words == frozenset({"é", "de"})
    with pytest.raises(ValueError, match="stop words"):
        script_aware("hi", ["है"])


def test_c4_fineweb_config_keeps_lines_without_terminal_punctuation():
    text = "\n".join([*ENGLISH_DOC.split("\n")[:3], "A heading with no full stop", "This line only trails off..."])
    default, fineweb = c4_quality(text), c4_quality(text, c4_config="fineweb")
    assert default == Verdict(False, ("min_sentences",))
    assert fineweb.kept_text == text
    assert (default.c4_config, fineweb.c4_config) == ("c4-default", "fineweb")
    # the switch turns off the punctuation rule and nothing else
    assert c4_quality(f"{text}\nShort line", c4_config="fineweb").kept_text == text
    assert c4_quality(f"{text}\nwe use cookies here", c4_config="fineweb").kept_text == text


def test_c4_fineweb_config_in_the_script_aware_variant():
    text = "\n".join(BENGALI)
    profile = script_aware("bn", ["আমাদের", "একটি"])
    for c4_config in ("c4-default", "fineweb"):  # its terminal punctuation has the danda, so both keep every line
        assert c4_quality(text, profile, c4_config).kept_text == text
    assert not c4_quality(text, ENGLISH).keep
    assert c4_quality(text, ENGLISH, "fineweb").kept_text == text


def test_c4_refuses_an_unknown_config():
    with pytest.raises(ValueError, match="c4_config"):
        c4_quality(ENGLISH_DOC, c4_config="dolma")

import math

from bda.audit.translationese import translationese_signals


def test_type_token_ratio_and_entropy():
    signals = translationese_signals("a a b b")
    assert signals["ttr"] == 0.5
    assert math.isclose(signals["unigram_entropy"], 1.0)


def test_window_caps_the_words_used():
    signals = translationese_signals("a a b c d e", max_words=2)
    assert signals == {"ttr": 0.5, "unigram_entropy": 0.0, "words": 2}


def test_empty_text():
    assert translationese_signals("  ") == {"ttr": 0.0, "unigram_entropy": 0.0, "words": 0}

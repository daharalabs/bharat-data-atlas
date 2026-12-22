import json

import pytest

from bda.tokenizer.fertility import Counter, fertility


def test_fertility_sums_not_means():
    """(tokens, words) of (2, 1) and (10, 10) give 12/11; the mean of the two ratios would be 1.5."""
    tokens = {"a": 2, "a b c d e f g h i j": 10}
    row = fertility(Counter("fake", tokens.__getitem__), tokens, "word")
    assert row["tokens"] == 12
    assert row["units"] == 11
    assert row["docs"] == 2
    assert row["skipped"] == 0
    assert row["fertility"] == pytest.approx(12 / 11)
    assert row["chars"] == 20
    assert row["tokens_per_char"] == pytest.approx(12 / 20)


def test_fertility_skips_zero_unit_docs():
    """A skipped document adds nothing to tokens, units or chars, and is never encoded."""
    seen = []

    def encode_len(text):
        seen.append(text)
        return 4

    row = fertility(Counter("fake", encode_len), iter(["", "one two", "  \n "]), "word")
    assert seen == ["one two"]
    assert (row["tokens"], row["units"], row["chars"], row["docs"], row["skipped"]) == (4, 2, 7, 1, 2)
    assert row["fertility"] == 2.0


@pytest.mark.parametrize("texts", [[], ["", "   "]])
def test_fertility_with_nothing_to_count_has_no_ratio(texts):
    """No counted document means no number: null in the results, never a made-up 0."""
    row = fertility(Counter("fake", len), texts, "word")
    assert row["fertility"] is None and row["tokens_per_char"] is None
    assert row["docs"] == 0 and row["skipped"] == len(texts)
    json.dumps(row, allow_nan=False)


def test_fertility_encodes_the_text_as_given_and_counts_chars_on_nfc():
    """The tokenizer applies its own normalisation (as in the lab harness); units and chars use NFC."""
    seen = []
    row = fertility(Counter("fake", lambda s: seen.append(s) or len(s)), ["cafe\u0301"], "word")
    assert seen == ["cafe\u0301"]
    assert (row["tokens"], row["chars"]) == (5, 4)


def test_fertility_passes_the_lexer():
    row = fertility(Counter("fake", len), ["x = 1"], "code", lexer="python")
    assert row["units"] == 3


@pytest.mark.parametrize(("kind", "match"), [("syllable", "faithful"), ("code", "lexer")])
def test_fertility_rejects_bad_arguments_even_with_no_texts(kind, match):
    with pytest.raises(ValueError, match=match):
        fertility(Counter("fake", len), [], kind)

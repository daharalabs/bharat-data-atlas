import unicodedata

import pytest

from bda.tokenizer.units import UNIT_KINDS, count_units


def test_unit_kinds():
    assert UNIT_KINDS == ("word", "faithful", "code", "latex", "json")


def test_word_units():
    assert count_units("The model learns.", "word") == 3


def test_faithful_units():
    """नमस्ते | , | दुनिया | ! : vowel signs and viramas (marks) stay inside their word."""
    assert count_units("नमस्ते, दुनिया!", "faithful") == 4


def test_faithful_zero_width_joiners_are_their_own_unit():
    """ZWJ and ZWNJ are format characters (not L, M or N), so the exact regex splits a word at them."""
    assert count_units("क्\u200dष", "faithful") == 3
    assert count_units("क्\u200cष", "faithful") == 3
    assert count_units("क्ष", "faithful") == 1


def test_code_units():
    """def f ( x ) : return x + 1: pygments' tokens, one each."""
    assert count_units("def f(x):\n    return x+1", "code", lexer="python") == 10


def test_latex_units():
    r"""\frac { a } { b } + 12.5 = x _ 1"""
    assert count_units(r"\frac{a}{b}+12.5=x_1", "latex") == 13


def test_json_units():
    """12, not the 13 of a hand count: pygments' JsonLexer emits the two closing braces as one token.

    Its tokens are: { | "name" | : | "get_weather" | , | "arguments" | : | { | "city" | : | "Pune" | }}
    """
    assert count_units('{"name": "get_weather", "arguments": {"city": "Pune"}}', "json") == 12


@pytest.mark.parametrize("kind", UNIT_KINDS)
@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_blank_text_has_no_units(kind, text):
    assert count_units(text, kind, lexer="python") == 0


def test_units_nfc_invariant():
    """Bengali with a nukta letter (U+09DC) and a two-part vowel sign (U+09CB)."""
    text = "\u09ac\u09dc \u099b\u09cb\u099f"
    nfd, nfc = unicodedata.normalize("NFD", text), unicodedata.normalize("NFC", text)
    assert nfd != nfc
    for kind in ("word", "faithful"):
        assert count_units(nfd, kind) == count_units(nfc, kind) == 2
    # latex counts a combining accent on its own, so this fails unless the text is normalised first
    assert count_units("e\u0301", "latex") == count_units("\u00e9", "latex") == 1


def test_unknown_kind_lists_the_kinds():
    with pytest.raises(ValueError, match="'word', 'faithful', 'code', 'latex', 'json'"):
        count_units("a", "syllable")


def test_code_needs_a_lexer():
    with pytest.raises(ValueError, match="lexer"):
        count_units("x = 1", "code")

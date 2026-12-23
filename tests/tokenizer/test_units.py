import json
import unicodedata

import pytest

from bda.tokenizer.fertility import Counter, fertility
from bda.tokenizer.units import UNIT_KINDS, count_units


def test_unit_kinds():
    assert UNIT_KINDS == ("word", "faithful", "code", "latex", "json")


def test_word_units():
    assert count_units("The model learns.", "word") == 3


def test_faithful_units():
    """नमस्ते | , | दुनिया | ! : vowel signs and viramas (marks) stay inside their word."""
    assert count_units("नमस्ते, दुनिया!", "faithful") == 4


def test_faithful_zwnj_does_not_split():
    """Malayalam for "Tamil Nadu" has a ZWNJ inside one word; ZWJ is the same kind of invisible joiner."""
    assert count_units("\u0d24\u0d2e\u0d3f\u0d34\u0d4d\u200c\u0d28\u0d3e\u0d1f\u0d4d", "faithful") == 1
    assert count_units("\u09b0\u200d\u09cd\u09af\u09be\u09ac", "faithful") == 1


@pytest.mark.parametrize(
    ("text", "units"),
    [
        ("a \u200c b", 2),  # a joiner on its own
        ("\u200d\u200c", 0),
        ("a\u00ad \u200b \ufeffb", 2),  # other format characters on their own
        ("\U0001f468\u200d\U0001f469", 2),  # emoji joined by ZWJ: the two emoji only
    ],
)
def test_faithful_format_characters_are_never_units(text, units):
    assert count_units(text, "faithful") == units


def test_code_units():
    """def f ( x ) : return x + 1: pygments' tokens, one each."""
    assert count_units("def f(x):\n    return x+1", "code", lexer="python") == 10


def test_latex_units():
    r"""\frac { a } { b } + 12.5 = x _ 1"""
    assert count_units(r"\frac{a}{b}+12.5=x_1", "latex") == 13


def test_code_units_whitespace_invariant():
    compact = "def f(x,y=[[1],[2]]):\n    return{'a':(x,y)}"
    spaced = "def f( x , y = [ [ 1 ] , [ 2 ] ] ) :\n        return { 'a' : ( x , y ) }"
    assert count_units(compact, "code", lexer="python") == count_units(spaced, "code", lexer="python")


def test_code_units_merged_brackets_are_split():
    """The C lexer emits "[[" and "]]" as one token each when the brackets touch, so this needs the split."""
    assert count_units("[[nodiscard]] int f(void);", "code", lexer="c") == 11
    assert count_units("[ [ nodiscard ] ] int f ( void ) ;", "code", lexer="c") == 11


def test_code_units_keep_operator_lexemes_whole():
    """a == b != c && d += 1: pygments types these as operators, which are not split."""
    assert count_units("a==b!=c&&d+=1", "code", lexer="javascript") == 9


@pytest.mark.parametrize(
    ("source", "lexer", "units"),
    [("=>", "javascript", 1), ("...", "javascript", 1), ("->", "rust", 1), ("a::B", "rust", 3)],
)
def test_code_units_keep_punctuation_typed_operators_whole(source, lexer, units):
    """pygments types =>, ..., -> and :: as punctuation, but each is one lexeme (Rust "::" only in context)."""
    assert count_units(source, "code", lexer=lexer) == units


def test_json_units_split_merged_brackets_and_separators():
    """Compact JSON { "a" : { } } lexes as { | "a" | :{}} and counts 6."""
    assert count_units('{"a":{}}', "json") == 6


def test_json_units():
    """{ "name" : "get_weather" , "arguments" : { "city" : "Pune" } }

    pygments' JsonLexer emits the two closing braces as one token, so punctuation is split per character.
    """
    assert count_units('{"name": "get_weather", "arguments": {"city": "Pune"}}', "json") == 13


def test_json_units_whitespace_invariant():
    """{ "name" : "f" , "args" : { "d" : [ [ 1 , -2.5e3 ] , [ ] , { } , true , null ] } }: 29 units."""
    value = {"name": "f", "args": {"d": [[1, -2.5e3], [], {}, True, None]}}
    dumps = [json.dumps(value, separators=(",", ":")), json.dumps(value), json.dumps(value, indent=2)]
    assert [count_units(d, "json") for d in dumps] == [29, 29, 29]


@pytest.mark.parametrize("kind", UNIT_KINDS)
@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_blank_text_has_no_units(kind, text):
    assert count_units(text, kind, lexer="python") == 0


def test_units_nfc_invariant():
    """"x \u2260 y" decomposes (NFD) to "=" plus a combining slash, which the faithful and latex patterns count apart,
    so both checks fail unless the text is normalised first. No canonical normalisation adds or removes whitespace, so
    word counts cannot differ; they are checked all the same."""
    nfc = "x \u2260 y"
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfd == "x =\u0338 y"
    for kind in ("word", "faithful", "latex"):
        assert count_units(nfd, kind) == count_units(nfc, kind) == 3, kind


def test_units_nfc_invariant_on_indic_text():
    """Bengali with a nukta letter (U+09DC) and a two-part vowel sign (U+09CB)."""
    text = "\u09ac\u09dc \u099b\u09cb\u099f"
    nfd, nfc = unicodedata.normalize("NFD", text), unicodedata.normalize("NFC", text)
    assert nfd != nfc
    for kind in ("word", "faithful"):
        assert count_units(nfd, kind) == count_units(nfc, kind) == 2


def test_unknown_kind_lists_the_kinds():
    with pytest.raises(ValueError, match="'word', 'faithful', 'code', 'latex', 'json'"):
        count_units("a", "syllable")


def test_code_needs_a_lexer():
    with pytest.raises(ValueError, match="lexer"):
        count_units("x = 1", "code")


def test_misspelled_lexer_raises_even_without_documents():
    counter = Counter("chars", len)
    with pytest.raises(ValueError, match="pyhton"):
        fertility(counter, [], "code", lexer="pyhton")

import json
import unicodedata
from pathlib import Path

import pytest
import regex
from tokenizers import Regex, Tokenizer, pre_tokenizers

from bda.tokenizer.flores import LANGS
from bda.tokenizer.train_bpe import SPECIALS, SPLIT_PATTERN, train_bpe

# The scripts the fixture and the split tests write in. A letter of any other script fails the test by name.
_SCRIPTS = ("Latin", "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada",
            "Malayalam", "Arabic", "Greek", "Han", "Ol_Chiki")
_NEUTRAL = regex.compile(r"[\p{Script=Common}\p{Script=Inherited}\p{Script=Unknown}\uFFFD]")
_SCRIPT = {name: regex.compile(rf"\p{{Script={name}}}") for name in _SCRIPTS}


def scripts_in(text: str) -> set[str]:
    """The Unicode scripts of ``text``, without Common, Inherited, Unknown and U+FFFD."""
    found = set()
    for char in text:
        if not _NEUTRAL.match(char):
            names = [name for name, pattern in _SCRIPT.items() if pattern.match(char)]
            assert names, f"U+{ord(char):04X} is of a script the test does not know"
            found.update(names)
    return found


def split(text: str) -> list[str]:
    return [piece for piece, _ in pre_tokenizers.Split(Regex(SPLIT_PATTERN), "isolated").pre_tokenize_str(text)]


def test_specials():
    assert len(SPECIALS) == len(set(SPECIALS)) == 256
    assert SPECIALS[:10] == ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|tool_call|>", "<|/tool_call|>",
                             "<|tool_result|>", "<|/tool_result|>", "<|think|>", "<|/think|>", "<|pad|>"]
    assert SPECIALS[10:23] == [f"<|lang_{code}|>" for code in LANGS.values()]
    assert SPECIALS[23:] == [f"<|reserved_{i}|>" for i in range(233)]


@pytest.mark.parametrize(("text", "pieces"), [
    ("AIकी", ["AI", "की"]),
    ("कीবাংলাதமிழ்", ["की", "বাংলা", "தமிழ்"]),
    (" की, नया", [" की", ",", " नया"]),
    ("2024 में", ["2", "0", "2", "4", " में"]),
    ("१२३", ["१", "२", "३"]),
    ("क्\u200dषत्रिय", ["क्\u200dषत्रिय"]),  # ZWJ, virama and matras stay in the word
    ("مَیں ہوں۔", ["مَیں", " ہوں", "۔"]),  # the harakat is of the Inherited script
    # punctuation that belongs to a script is never part of a word
    ("ہے۔", ["ہے", "۔"]),
    ("پاکستان۔اور", ["پاکستان", "۔", "اور"]),
    ("۵۰٪ ۔", ["۵", "۰", "٪", " ۔"]),
    ("डॉ॰ शर्मा", ["डॉ", "॰", " शर्मा"]),
    ("ᱚ᱾", ["ᱚ", "᱾"]),
    ('ہے۔"\nاور', ["ہے", '۔"\n', "اور"]),  # a run of punctuation takes the common marks with it
    (' "۔', [' "۔']),
    ("۔॰!", ["۔", "॰!"]),  # but not the punctuation of a second script
    # ZWNJ and ZWJ stay inside a word
    ("क्\u200cषत्रिय می\u200cروم", ["क्\u200cषत्रिय", " می\u200cروم"]),
    ("র\u200d্যাব", ["র\u200d্যাব"]),
    ("৳ab ॰x", ["৳", "ab", " ॰", "x"]),  # symbols that belong to a script do not reach the next word
    ("π≈3.14 αβ汉字ᱚᱞ", ["π", "≈", "3", ".", "1", "4", " αβ", "汉字", "ᱚᱞ"]),
    ("it's\n    x", ["it", "'s", "\n", "   ", " x"]),
])
def test_split(text, pieces):
    assert split(text) == pieces


def test_split_keeps_every_character():
    text = "a\r\n\r\n \t \u00a0🇮🇳 1️⃣ \U000e0001\u0378 𝐀x ـتاب"
    assert "".join(split(text)) == text


def test_no_cross_script_tokens(trained, held_out):
    path = trained(4096)
    tokenizer = Tokenizer.from_file(str(path))
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))["model"]["vocab"]
    decoder = tokenizer.decoder
    crossed = {text for text in (decoder.decode([token]) for token in vocab) if len(scripts_in(text)) > 1}
    assert not crossed
    # a token with part of a character decodes to U+FFFD, so also check what each token covers in real text
    for line in held_out:
        line = unicodedata.normalize("NFC", line)
        for start, end in tokenizer.encode(line).offsets:
            assert len(scripts_in(line[start:end])) <= 1, line[start:end]


def test_specials_follow_the_merges(trained):
    tokenizer = Tokenizer.from_file(str(trained(4096)))
    assert tokenizer.get_vocab_size() == 4096
    assert tokenizer.get_vocab_size(with_added_tokens=False) == 4096 - 256
    assert [tokenizer.token_to_id(s) for s in SPECIALS] == list(range(4096 - 256, 4096))
    assert tokenizer.encode("<|im_start|>a<|im_end|>").ids[::2] == [tokenizer.token_to_id("<|im_start|>"),
                                                                  tokenizer.token_to_id("<|im_end|>")]


def test_newlines_are_learned_not_the_escape(trained):
    tokenizer = Tokenizer.from_file(str(trained(4096)))
    decoded = [tokenizer.decoder.decode([token]) for token in tokenizer.get_vocab(with_added_tokens=False)]
    assert any("\n" in text and len(text) > 1 for text in decoded)
    assert not any("\u2028" in text for text in decoded)


def test_training_is_deterministic(trained, corpus_dir, tmp_path):
    again = train_bpe(corpus_dir, 4096, tmp_path / "tokenizer.json", specials=SPECIALS)
    assert again.read_bytes() == trained(4096).read_bytes()


def test_vocab_size_must_hold_bytes_and_specials(corpus_dir, tmp_path):
    with pytest.raises(ValueError, match="at least 512"):
        train_bpe(corpus_dir, 511, tmp_path / "tokenizer.json", specials=SPECIALS)
    assert not (tmp_path / "tokenizer.json").exists()


def test_warns_when_the_corpus_has_too_few_merges(corpus_dir, tmp_path):
    with pytest.warns(UserWarning, match="min_frequency"):
        train_bpe(corpus_dir, 4096, tmp_path / "tokenizer.json", specials=SPECIALS, min_frequency=1_000_000)

r"""Byte-level BPE on the tokenizer corpus, in which no token crosses two scripts.

Text is normalised to NFC, cut into pieces by one regular expression, and each piece is turned into bytes. BPE never
merges across pieces, so what a piece may hold is what a token may hold.

The expression (``SPLIT_PATTERN``) is GPT-4's split, changed for Indic text. In Oniguruma's syntax, with
``<script>`` one script of ``SCRIPTS`` and::

    join        = \p{Inherited}[\p{Common}&&[\p{L}\p{M}]]
    prefix      = (?:(?![\r\n\p{L}\p{M}\p{N}])\p{Common})?+
    word        = [\p{<script>}&&\P{N}&&\P{P}]
    mark        = [[\p{Common}\p{Inherited}]&&[^\s\p{L}\p{N}]]        punctuation and symbols of no script
    script_mark = [\p{<script>}&&[\p{P}\p{S}]]                        punctuation and symbols of one script

it is these alternatives, in order::

    '(?i:[sdmt]|ll|ve|re)                             English contractions
    prefix (?: word[word join]*+                      a word of one script, for each script
             | [\p{Common}&&[\p{L}\p{M}]][join]*+ )   a word of letters that belong to no script
    \p{N}                                             one digit
     ?(?: mark*+ script_mark [script_mark mark]*+     punctuation and symbols of one script, for each script
        | mark++ )[\r\n]*                             punctuation, symbols and emoji of no script
    \s*[\r\n]
    \s+(?!\S)
    \s+
    [\s\S]                                            anything else, one character at a time

What differs from GPT-4's:

* A word takes its combining marks and joiners (matras, virama, harakat, ZWJ, ZWNJ), which ``\p{L}`` leaves out.
* A word has the letters, marks and symbols of one script, so "AIकी" is two pieces.
* No punctuation is part of a word, except a Common mark as its first character (as in GPT-4). Punctuation that
  belongs to a script (the Urdu full stop, the Devanagari abbreviation sign) goes with the punctuation around it,
  up to the punctuation of a second script.
* The one character a word may start with (a space, a bracket) is of the Common script, so a symbol of one script
  (the Bengali taka sign) does not join another's word.
* A digit is a piece by itself.
* A script that is not in ``SCRIPTS``, and a character newer than Oniguruma's Unicode tables, is a piece per
  character: its tokens never go beyond one character.
"""
import warnings
from collections.abc import Iterable
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from bda.tokenizer.corpus import read_corpus
from bda.tokenizer.flores import LANGS

_CONTROL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>",
            "<|/tool_result|>", "<|think|>", "<|/think|>", "<|pad|>"]
_NAMED = _CONTROL + [f"<|lang_{code}|>" for code in LANGS.values()]
SPECIALS: list[str] = _NAMED + [f"<|reserved_{i}|>" for i in range(256 - len(_NAMED))]

# Latin and the corpus's Indic scripts first, since the alternatives are tried in this order
SCRIPTS = (  # noqa: SIM905 - one string reads better than a hundred-item list
    "Latin Devanagari Bengali Tamil Telugu Arabic Gujarati Kannada Malayalam Oriya Gurmukhi Greek Cyrillic Han "
    "Hiragana Katakana Hangul Bopomofo Hebrew Armenian Georgian Syriac Thaana Nko Ethiopic Thai Lao Myanmar Khmer "
    "Tibetan Mongolian Sinhala Ol_Chiki Meetei_Mayek Syloti_Nagri Saurashtra Lepcha Limbu Chakma Tirhuta Modi "
    "Sharada Grantha Brahmi Kaithi Mro Sora_Sompeng Warang_Citi Wancho Takri Khojki Multani Mahajani Siddham Dogra "
    "Gunjala_Gondi Masaram_Gondi Nandinagari Toto Tangsa Nag_Mundari Gurung_Khema Kirat_Rai Ol_Onal Tulu_Tigalari "
    "Sunuwar Newa Bhaiksuki Zanabazar_Square Soyombo Marchen Ahom Khudawadi Balinese Javanese Sundanese Cham Tai_Le "
    "New_Tai_Lue Tai_Tham Tai_Viet Buginese Batak Rejang Lisu Miao Yi Vai Adlam Osage Hanifi_Rohingya Cherokee "
    "Canadian_Aboriginal Tifinagh Coptic"
).split()


def _split_pattern() -> str:
    join = r"\p{Inherited}[\p{Common}&&[\p{L}\p{M}]]"
    prefix = r"(?:(?![\r\n\p{L}\p{M}\p{N}])\p{Common})?+"
    own = [rf"[\p{{{script}}}&&\P{{N}}&&\P{{P}}]" for script in SCRIPTS]
    words = [rf"{chars}[{chars}{join}]*+" for chars in own]
    words.append(rf"[\p{{Common}}&&[\p{{L}}\p{{M}}]][{join}]*+")
    mark = r"[[\p{Common}\p{Inherited}]&&[^\s\p{L}\p{N}]]"
    script_marks = [rf"[\p{{{script}}}&&[\p{{P}}\p{{S}}]]" for script in SCRIPTS]
    runs = [rf"{mark}*+{chars}[{chars}{mark}]*+" for chars in script_marks]
    # tried only when a mark of some script comes next, so that other punctuation does not go through them all
    ahead = rf"(?={mark}*+[^\p{{Common}}\p{{Inherited}}\s\p{{L}}\p{{N}}])"
    return "|".join([
        r"'(?i:[sdmt]|ll|ve|re)",
        rf"{prefix}(?:{'|'.join(words)})",
        r"\p{N}",
        rf" ?(?:{ahead}(?:{'|'.join(runs)})|{mark}++)[\r\n]*",
        r"\s*[\r\n]",
        r"\s+(?!\S)",
        r"\s+",
        r"[\s\S]",
    ])


SPLIT_PATTERN = _split_pattern()


def save(tokenizer: Tokenizer, out: Path) -> Path:
    """Write ``tokenizer`` to ``out`` through a temporary file, so a stopped run leaves no half file."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".tmp")
    tokenizer.save(str(part))
    part.replace(out)
    return out


def train_raw(documents: Iterable[str], vocab_size: int, min_frequency: int) -> Tokenizer:
    """A byte-level BPE with ``vocab_size`` tokens at most, the 256 bytes among them and no special tokens."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(documents, trainer)
    return tokenizer


_train = train_raw


def train_bpe(corpus_dir: Path, vocab_size: int, out: Path, *, specials: list[str], min_frequency: int = 2) -> Path:
    """Train on the corpus in ``corpus_dir`` and write ``tokenizer.json`` to ``out``.

    ``vocab_size`` counts the 256 bytes and the ``specials``, which take the ids after the last merge. With too
    little text the vocabulary ends up smaller than asked, and a warning says so.
    """
    least = 256 + len(specials)
    if vocab_size < least:
        raise ValueError(f"vocab_size {vocab_size}: it must be at least {least}, for 256 bytes and the specials")
    if len(set(specials)) != len(specials):
        raise ValueError("specials has the same token twice")
    tokenizer = _train(read_corpus(corpus_dir), vocab_size - len(specials), min_frequency)
    tokenizer.add_special_tokens(specials)
    if tokenizer.get_vocab_size() < vocab_size:
        warnings.warn(f"{tokenizer.get_vocab_size()} tokens, not {vocab_size}: no more pairs reach "
                      f"min_frequency={min_frequency}", stacklevel=2)
    return save(tokenizer, out)

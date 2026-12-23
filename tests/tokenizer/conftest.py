"""A made-up mixed-script corpus of about 2 MB for the BPE tests, and tokenizers trained on it once per session.

The words are random syllables, so there is nothing to license. Words of two scripts, digits and punctuation are
often written together ("AIकी"), which is what the script split has to keep apart. A few two-script compounds come
back often enough that a BPE without that split merges across them.
"""
import json
import random
import unicodedata

import pytest

from bda.tokenizer.corpus import MANIFEST, NEWLINE
from bda.tokenizer.train_bpe import SPECIALS, train_bpe

# first code point of each Indic block; consonants sit at +0x15..+0x39 and vowel signs at +0x3E..+0x4D
_BLOCKS = (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)
_ZWNJ, _ZWJ = "\u200c", "\u200d"


def _chars(first: int, last: int, kind: str) -> list[str]:
    return [c for c in map(chr, range(first, last + 1)) if unicodedata.category(c).startswith(kind)]


def _word_lists(rng: random.Random) -> list[list[str]]:
    def words(onsets: list[str], endings: list[str]) -> list[str]:
        return ["".join(rng.choice(onsets) + rng.choice(endings) for _ in range(rng.randint(1, 4)))
                for _ in range(1500)]

    lists = [words(_chars(base + 0x15, base + 0x39, "L"), ["", ""] + _chars(base + 0x3E, base + 0x4D, "M"))
             for base in _BLOCKS]
    lists.append(words(_chars(0x0627, 0x064A, "L"), ["", "", "\u064e", "\u064f", "\u0650"]))  # Arabic (Urdu)
    lists.append(words(list("bcdfghjklmnprstvw"), ["a", "e", "i", "o", "u", "er", "ing", ""]))  # Latin
    return lists


def _line(rng: random.Random, lists: list[list[str]], weights: list[float]) -> str:
    script = rng.randrange(len(lists))
    compounds = [a[0] + b[0] for a, b in zip(lists, lists[1:] + lists[:1], strict=True)]
    parts = []
    for _ in range(rng.randint(5, 20)):
        word = rng.choices(lists[script], weights)[0]
        roll = rng.random()
        if roll < 0.08:  # two scripts with nothing between them
            word += rng.choices(rng.choice(lists), weights)[0]
        elif roll < 0.12:
            word += str(rng.randrange(100_000))
        elif roll < 0.16:
            word += rng.choice([",", ".", "?", "।", "॥", "۔", "؟", "॰", "৳", "!", " —", "'s", "😀", "👩\u200d💻", "…"])
        elif roll < 0.18:
            word = rng.choice('("-_“') + word
        elif roll < 0.19:
            word += rng.choice([_ZWNJ, _ZWJ]) + word
        elif roll < 0.29:
            word = rng.choice(compounds)
        parts.append(word)
    return " ".join(parts)


def _code(rng: random.Random, names: list[str]) -> str:
    name, other = rng.choice(names), rng.choice(names)
    return f"def {name}({other}, x={rng.randrange(1000)}):\n    if x > 0:\n\treturn {other}.{name}(x) # {name}\n"


def mixed_documents(seed: int, size: int) -> list[str]:
    """Documents of about ``size`` bytes of UTF-8 together. Every seed draws from the same words."""
    lists = _word_lists(random.Random(0))
    weights = [1 / rank for rank in range(1, 1501)]
    rng = random.Random(seed)
    documents, total = [], 0
    while total < size:
        if rng.random() < 0.08:
            document = _code(rng, lists[-1])
        else:
            document = "\n".join(_line(rng, lists, weights) for _ in range(rng.randint(1, 3)))
        documents.append(document)
        total += len(document.encode("utf-8"))
    return documents


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory):
    """The fixture in the layout ``read_corpus`` reads: two part files and a manifest that names them."""
    out = tmp_path_factory.mktemp("corpus")
    documents = mixed_documents(seed=1, size=2_000_000)
    for name, part in (("a", documents[::2]), ("b", documents[1::2])):
        lines = "".join(d.replace("\n", NEWLINE) + "\n" for d in part)
        (out / f"{name}.txt").write_text(lines, encoding="utf-8", newline="\n")
    (out / MANIFEST).write_text(json.dumps({"parts": {"a": {}, "b": {}}}), encoding="utf-8")
    return out


@pytest.fixture(scope="session")
def held_out():
    """200 lines that are not in the corpus, made of the same words."""
    return [line for document in mixed_documents(seed=2, size=200_000) for line in document.split("\n")][:200]


@pytest.fixture(scope="session")
def trained(corpus_dir, tmp_path_factory):
    """``trained(vocab_size)``: the path of the tokenizer of that size, trained once."""
    done = {}

    def get(vocab_size: int):
        if vocab_size not in done:
            out = tmp_path_factory.mktemp(f"bpe{vocab_size}") / "tokenizer.json"
            done[vocab_size] = train_bpe(corpus_dir, vocab_size, out, specials=SPECIALS)
        return done[vocab_size]

    return get

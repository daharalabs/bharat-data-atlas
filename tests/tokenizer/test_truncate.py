import json
import unicodedata

import pytest
from tokenizers import Tokenizer

from bda.tokenizer.train_bpe import SPECIALS
from bda.tokenizer.truncate import truncate

LINES = [
    "আমি বাংলায় গান গাই, ১৯৭১ সালের ৳৫০।",
    "\u09dc\u09bc " + unicodedata.normalize("NFD", "কোথায় যাচ্ছ বড়ো"),  # NFD input with nukta
    "def f(x):\n    return {'a': x[0] >= 3.14}\t# ok\r\n",
    "🇮🇳 👩\u200d💻 1️⃣ 😀😀",
    "میں اردو بولتا ہوں۔ کیا آپ بھی؟ ۲۰۲۶",
    "क्\u200dष AIकी 汉字 ᱚᱞ \U000e0001\u0378",
    "  leading and trailing  \n\n",
    "",
]


def load(path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def merges(path) -> list:
    return json.loads(path.read_text(encoding="utf-8"))["model"]["merges"]


def test_truncation_equals_direct_training(trained, held_out, tmp_path):
    """The prefix property: it holds, ties included (tested with ``tokenizers`` 0.23.3).

    If a new version breaks it, Task 11 has to train every vocabulary size by itself.
    """
    cut = truncate(trained(4096), 2048, tmp_path / "tokenizer.json")
    direct = trained(2048)
    assert merges(cut) == merges(direct)
    assert len(merges(cut)) == 2048 - 512
    a, b = load(cut), load(direct)
    assert a.get_vocab() == b.get_vocab()
    assert len(held_out) == 200
    for line in held_out:
        assert a.encode(line).ids == b.encode(line).ids


@pytest.mark.parametrize("vocab_size", [512, 2048, 4096])
def test_truncate_keeps_specials_and_roundtrips(trained, tmp_path, vocab_size):
    tokenizer = load(truncate(trained(4096), vocab_size, tmp_path / "tokenizer.json"))
    assert sorted(tokenizer.get_vocab().values()) == list(range(vocab_size))
    assert [tokenizer.token_to_id(s) for s in SPECIALS] == list(range(vocab_size - 256, vocab_size))
    added = tokenizer.get_added_tokens_decoder()
    assert all(added[i].special for i in range(vocab_size - 256, vocab_size))
    for line in LINES:
        assert tokenizer.decode(tokenizer.encode(line).ids) == unicodedata.normalize("NFC", line)
    text = "<|im_start|>বাংলা<|im_end|><|reserved_232|>"
    ids = tokenizer.encode(text).ids
    assert ids[0] == tokenizer.token_to_id("<|im_start|>") and ids[-1] == vocab_size - 1
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    assert tokenizer.decode(ids) == "বাংলা"


def test_truncate_counts_tokens_not_merges(trained, tmp_path):
    """A merge that spells a token there is already takes no id, so it takes no place in the size."""
    data = json.loads(trained(4096).read_text(encoding="utf-8"))
    ranked = data["model"]["merges"]
    known = set(json.loads(trained(512).read_text(encoding="utf-8"))["model"]["vocab"])  # the 256 bytes
    for rank, (left, right) in enumerate(ranked):
        token = left + right
        known.add(token)
        other = next(([token[:i], token[i:]] for i in range(1, len(token))
                      if i != len(left) and token[:i] in known and token[i:] in known), None)
        if other:
            break
    ranked.insert(rank + 1, other)  # a second way to the same token
    source = tmp_path / "doubled.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    cut = truncate(source, 2048, tmp_path / "tokenizer.json")
    assert len(merges(cut)) == 2048 - 512 + 1
    assert load(cut).get_vocab() == load(trained(2048)).get_vocab()


@pytest.mark.parametrize("vocab_size", [511, 4097])
def test_truncate_refuses_sizes_it_cannot_make(trained, tmp_path, vocab_size):
    with pytest.raises(ValueError, match="between 512 and 4096"):
        truncate(trained(4096), vocab_size, tmp_path / "tokenizer.json")
    assert not (tmp_path / "tokenizer.json").exists()

"""A tiny tokenizer of the proxy's kind (NFC, our split pattern, byte-level BPE, specials) for the shard tests."""
from pathlib import Path

import pytest

from bda.tokenizer.train_bpe import save, train_raw

_TEXT = [
    "the quick brown fox jumps over the lazy dog, again and again",
    "আমি বাংলায় গান গাই। আমি বাংলায় কথা বলি।",
    "def f(x):\n    return {'a': x[0] >= 3.14}",
    "नमस्ते दुनिया 😀 🇮🇳",
]


@pytest.fixture(scope="session")
def tiny_tokenizer(tmp_path_factory) -> Path:
    tokenizer = train_raw(_TEXT * 20, 400, 2)
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    return save(tokenizer, tmp_path_factory.mktemp("tok") / "tokenizer.json")

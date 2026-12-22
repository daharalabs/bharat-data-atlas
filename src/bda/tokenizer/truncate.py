"""A smaller tokenizer out of a larger one: BPE learns its merges in rank order, so the first of them are the merges
of a smaller training. ``tests/tokenizer/test_truncate.py`` checks that against a direct training."""
import json
from pathlib import Path

from tokenizers import Tokenizer, pre_tokenizers

from bda.tokenizer.train_bpe import save


def truncate(tokenizer_json: Path, vocab_size: int, out: Path) -> Path:
    """Write to ``out`` the tokenizer of ``tokenizer_json`` cut to ``vocab_size`` tokens.

    It keeps the 256 byte tokens, the merges in rank order until the size is reached, and every added (special)
    token, which take the ids after the last kept merge. So the ids are 0 to ``vocab_size - 1``.
    """
    data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    model, added = data["model"], sorted(data["added_tokens"], key=lambda token: token["id"])
    ranked = sorted(model["vocab"], key=model["vocab"].get)
    if set(ranked[:256]) != set(pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError(f"{tokenizer_json}: ids 0 to 255 are not the 256 byte tokens")
    least, most = 256 + len(added), len(ranked) + len(added)
    if not least <= vocab_size <= most:
        raise ValueError(f"vocab_size {vocab_size}: {tokenizer_json} can be cut to between {least} and {most}")
    vocab = {token: number for number, token in enumerate(ranked[:256])}
    merges = []
    for pair in model["merges"]:
        if len(vocab) == vocab_size - len(added):
            break
        # a merge may spell a token there is already, so the size is counted in tokens, not merges
        vocab.setdefault("".join(pair), len(vocab))
        merges.append(pair)
    for number, token in enumerate(added):
        token["id"] = len(vocab) + number
    model["vocab"], model["merges"], data["added_tokens"] = vocab, merges, added
    return save(Tokenizer.from_str(json.dumps(data, ensure_ascii=False)), out)

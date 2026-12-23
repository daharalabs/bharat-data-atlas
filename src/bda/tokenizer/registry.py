"""The tokenizers under comparison, loaded as token counters without special tokens.

Hugging Face entries are pinned to a commit, so a later run reads the same file. Only ``tokenizer.json`` is
downloaded, never weights. Every listed repository ships one, so there is no ``transformers`` fallback.
Sarvam-30B and Qwen3.8 are pinned to the commits the lab measured (published table, see experiments/E2).
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from bda.tokenizer.fertility import Counter


def _hf(repo: str, revision: str) -> dict:
    return {"kind": "hf", "repo": repo, "revision": revision}


TOKENIZERS: dict[str, dict] = {
    "gemma-4": _hf("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
    "sarvam-30b": _hf("sarvamai/sarvam-30b", "071ae95e933605ca1104a6b4524a36a98488efa4"),
    "qwen3.8": _hf("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "llama-4": _hf("unsloth/Llama-4-Scout-17B-16E-Instruct", "afd8e498c87bda51c7ea8ec68ea2f7c066e6340b"),
    "deepseek-v4": _hf("deepseek-ai/DeepSeek-V4-Flash-Base", "8855555deef230a27a21a8d6f294b7b7497759b6"),
    "krutrim-2": _hf("krutrim-ai-labs/Krutrim-2-instruct", "b2f4411404153b4afe4b8c721bd5ca5dc3481b89"),
    "brahmic-131k": _hf("theschoolofai/BrahmicTokenizer-131K", "93df154cbc9dbf038a222c010d9b43906a8a72c3"),
    "o200k": {"kind": "tiktoken", "encoding": "o200k_base", "revision": None},
}


@dataclass
class ResolvedCounter(Counter):
    """A Counter that also says which tokenizer file or package version it came from."""

    revision: str


def load_counter(name: str) -> ResolvedCounter:
    """The counter for a registry name. Text is encoded as ordinary text: no BOS, EOS or other added token."""
    if name not in TOKENIZERS:
        raise ValueError(f"unknown tokenizer {name!r}; expected one of {sorted(TOKENIZERS)}")
    entry = TOKENIZERS[name]
    if entry["kind"] == "tiktoken":
        encoding = tiktoken.get_encoding(entry["encoding"])
        return ResolvedCounter(name, lambda s: len(encoding.encode_ordinary(s)), f"tiktoken-{tiktoken.__version__}")
    if entry["kind"] == "file":
        return counter_from_file(name, Path(entry["path"]))
    try:
        path = Path(hf_hub_download(entry["repo"], "tokenizer.json", revision=entry["revision"]))
    except Exception as error:
        raise RuntimeError(f"{name}: cannot fetch tokenizer.json from {entry['repo']}: {error}") from error
    return _counter(name, path, path.parent.name)  # the cache keeps each file under snapshots/<commit>/


def counter_from_file(name: str, path: Path) -> ResolvedCounter:
    """The counter of a ``tokenizer.json`` on disk, its revision the file's sha256."""
    return _counter(name, path, f"sha256:{hashlib.sha256(Path(path).read_bytes()).hexdigest()}")


def _counter(name: str, path: Path, revision: str) -> ResolvedCounter:
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return ResolvedCounter(name, lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids), revision)

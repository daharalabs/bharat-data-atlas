"""The proxy's shard format, ``bda-shard-v1``. A shard is four files beside each other:

* ``<stem>.bin``: little-endian uint16, the tokens of each document followed by ``<|endoftext|>``;
* ``<stem>.idx.npy``: int64 offsets into them, ``doc_count + 1`` of them, starting at 0;
* ``<stem>.docs.parquet``: ``doc_id``, ``n_tokens`` (EOS included), ``n_bytes`` (of the text tokens, which is the
  UTF-8 length of the NFC text), ``source_id`` and ``lang``;
* ``<stem>.json``: the manifest, with the sha256 of the tokenizer and of the ``.bin`` file.

The manifest is written last, so a shard with a manifest is whole.
"""
import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders

SCHEMA = "bda-shard-v1"
SPLITS = ("train", "eval")
EOS = "<|endoftext|>"
DOCS_SCHEMA = pa.schema([("doc_id", pa.string()), ("n_tokens", pa.int32()), ("n_bytes", pa.int64()),
                         ("source_id", pa.string()), ("lang", pa.string())])
_SUFFIXES = (".bin", ".idx.npy", ".docs.parquet", ".json")  # the manifest last
_BATCH_DOCS = 1_000


@dataclass(frozen=True)
class ShardInfo:
    stem: Path
    pack_id: str
    lane: str
    split: str
    slice: str | None
    token_count: int
    doc_count: int
    tokenizer_sha256: str
    manifest_sha256: str


def _file(stem: Path, suffix: str) -> Path:
    return stem.with_name(stem.name + suffix)  # not with_suffix: a pack id may have dots


def _info(stem: Path, raw: bytes) -> ShardInfo:
    """The shard at ``stem``, whose manifest has the bytes ``raw``."""
    manifest = json.loads(raw)
    fields = ("pack_id", "lane", "split", "slice", "token_count", "doc_count", "tokenizer_sha256")
    return ShardInfo(stem=stem, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                     **{name: manifest[name] for name in fields})


def _load_tokenizer(path: Path) -> tuple[Tokenizer, str, int, np.ndarray]:
    """The tokenizer at ``path``, its sha256, the id of EOS and the length in bytes of each id's token."""
    raw = Path(path).read_bytes()
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    # "<|endoftext|>" written in a document is text, not the end of one
    tokenizer.encode_special_tokens = True
    vocab = tokenizer.get_vocab(with_added_tokens=True)
    if max(vocab.values()) >= 1 << 16:
        raise ValueError(f"{path}: has id {max(vocab.values())}, which does not fit uint16")
    eos = tokenizer.token_to_id(EOS)
    if eos is None:
        raise ValueError(f"{path}: has no {EOS} token")
    if not isinstance(tokenizer.decoder, decoders.ByteLevel):
        raise TypeError(f"{path}: not a byte-level tokenizer, so the bytes of its tokens cannot be counted")
    lengths = np.zeros(max(vocab.values()) + 1, np.int64)
    for token, number in vocab.items():
        lengths[number] = len(token)  # byte-level: one character stands for one byte
    for number, added in tokenizer.get_added_tokens_decoder().items():
        lengths[number] = len(added.content.encode("utf-8"))
    return tokenizer, hashlib.sha256(raw).hexdigest(), eos, lengths


def _encode(docs: Iterable[tuple[str, str]], tokenizer: Tokenizer) -> Iterator[tuple[str, list[int] | None]]:
    """``(doc_id, ids)`` of every document, ``ids`` None for an empty or whitespace-only one."""
    for batch in batched(docs, _BATCH_DOCS):
        texts = [text for _, text in batch if text.strip()]
        encodings = iter(tokenizer.encode_batch_fast(texts, add_special_tokens=False))
        for doc_id, text in batch:
            yield doc_id, next(encodings).ids if text.strip() else None


def write_shard(docs: Iterable[tuple[str, str]], tokenizer_path: Path, out_stem: Path, *, pack_id: str, lane: str,
                split: str, source_id: str, lang: str | None, slice_name: str | None = None,
                max_tokens: int | None = None, sources: Sequence[Mapping] = ()) -> ShardInfo:
    """Tokenize ``docs``, ``(doc_id, text)`` pairs, into the shard ``out_stem`` and return it.

    Empty and whitespace-only documents are left out and counted (``skipped_empty``). With ``max_tokens`` the shard
    ends before the first document that would take it past that many tokens, EOS included. ``sources`` says where the
    documents came from (sample manifest sha256s and revisions) and is copied into the manifest. A shard with no
    documents is an error. Every file is written to ``*.tmp`` first, so a call that fails while reading, tokenizing
    or writing leaves a shard that was there as it was.
    """
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not one of {SPLITS}")
    tokenizer, tokenizer_sha256, eos, lengths = _load_tokenizer(tokenizer_path)
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    finals = [_file(stem, suffix) for suffix in _SUFFIXES]
    tmps = [_file(path, ".tmp") for path in finals]
    bin_tmp, idx_tmp, docs_tmp, manifest_tmp = tmps
    try:
        digest = hashlib.sha256()
        offsets, skipped = [0], 0
        rows = {name: [] for name in DOCS_SCHEMA.names}
        with bin_tmp.open("wb") as file:
            for doc_id, ids in _encode(docs, tokenizer):
                if ids is None:
                    skipped += 1
                    continue
                if max_tokens is not None and offsets[-1] + len(ids) + 1 > max_tokens:
                    break
                data = np.array([*ids, eos], "<u2").tobytes()
                file.write(data)
                digest.update(data)
                offsets.append(offsets[-1] + len(ids) + 1)
                for name, value in zip(DOCS_SCHEMA.names,
                                       (doc_id, len(ids) + 1, int(lengths[ids].sum()), source_id, lang), strict=True):
                    rows[name].append(value)
        if len(offsets) == 1:
            raise ValueError(f"{stem}: no documents to write ({skipped} empty, max_tokens={max_tokens})")
        with idx_tmp.open("wb") as file:  # np.save would add ".npy" to the name
            np.save(file, np.array(offsets, np.int64))
        pq.write_table(pa.table(rows, schema=DOCS_SCHEMA), docs_tmp)
        manifest = {
            "schema": SCHEMA, "pack_id": pack_id, "lane": lane, "split": split, "slice": slice_name,
            "tokenizer_sha256": tokenizer_sha256, "vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
            "eos_id": eos, "token_count": offsets[-1], "doc_count": len(offsets) - 1, "skipped_empty": skipped,
            "bin_sha256": digest.hexdigest(), "sources": sources,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        raw = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        manifest_tmp.write_bytes(raw)
        finals[-1].unlink(missing_ok=True)  # never an older manifest over newer files
        for tmp, final in zip(tmps, finals, strict=True):
            os.replace(tmp, final)
    finally:
        for tmp in tmps:
            tmp.unlink(missing_ok=True)
    return _info(stem, raw)


def open_shard(info: ShardInfo) -> tuple[np.memmap, np.ndarray]:
    """The shard's tokens, mapped from disk, and the offset at which each document starts (and the last one ends)."""
    offsets = np.load(_file(info.stem, ".idx.npy"))
    tokens = np.memmap(_file(info.stem, ".bin"), dtype="<u2", mode="r")
    found = (len(offsets) - 1, int(offsets[-1]), len(tokens))
    if found != (info.doc_count, info.token_count, info.token_count):
        raise ValueError(f"{info.stem}: does not match its manifest: {found[0]} documents, {found[1]} tokens in the "
                         f"index and {found[2]} in the .bin, not {info.doc_count} and {info.token_count}")
    return tokens, offsets


def discover_shards(root: Path, split: str, tokenizer_sha256: str) -> list[ShardInfo]:
    """The shards of ``split`` anywhere under ``root``, sorted by name. Other JSON files are passed over.

    A shard of another tokenizer, a name used twice and a missing file are errors.
    """
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not one of {SPLITS}")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root}: no such folder of shards")
    found: dict[str, ShardInfo] = {}
    for path in sorted(root.rglob("*.json")):
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA or manifest["split"] != split:
            continue
        name = path.name.removesuffix(".json")
        if manifest["tokenizer_sha256"] != tokenizer_sha256:
            raise ValueError(f"{path}: made with the tokenizer {manifest['tokenizer_sha256']}, "
                             f"not {tokenizer_sha256}")
        if name in found:
            raise ValueError(f"duplicate shard name {name!r}: {found[name].stem} and {path.with_name(name)}")
        for suffix in _SUFFIXES[:-1]:
            sibling = _file(path.with_name(name), suffix)
            if not sibling.is_file():
                raise FileNotFoundError(f"{sibling}: missing, but {path.name} is there")
        found[name] = _info(path.with_name(name), raw)
    return [found[name] for name in sorted(found)]


def shard_set_sha256(shards: list[ShardInfo]) -> str:
    """One sha256 for a set of shards: that of the sorted lines ``"<name> <manifest sha256>"``."""
    lines = sorted(f"{info.stem.name} {info.manifest_sha256}\n" for info in shards)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()

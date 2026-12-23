"""The proxy's shard format, ``bda-shard-v1``. A shard is four files beside each other:

* ``<stem>.bin``: little-endian uint16, the tokens of each document followed by ``<|endoftext|>``;
* ``<stem>.idx.npy``: int64 offsets into them, ``doc_count + 1`` of them, starting at 0;
* ``<stem>.docs.parquet``: ``doc_id``, ``n_tokens`` (EOS included), ``n_bytes`` (of the text tokens, which is the
  UTF-8 length of the NFC text), ``source_id`` and ``lang``;
* ``<stem>.json``: the manifest, with the sha256 of the tokenizer, of the ``.bin`` file and of the document rows.

The manifest is written last, so a shard with a manifest is whole.

A shard is identified by what is in it (``manifest_sha256``, over the manifest fields of ``_IDENTITY``), not by when
or from what it was built: the same documents built again with the same names and tokenizer have the same identity.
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
# created_utc, skipped_empty and sources are not part of it
_IDENTITY = ("schema", "split", "pack_id", "lane", "slice", "tokenizer_sha256", "vocab_size", "eos_id", "token_count",
             "doc_count", "bin_sha256", "docs_sha256")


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
    manifest_sha256: str  # of the manifest's identity fields, not of the file


def _file(stem: Path, suffix: str) -> Path:
    return stem.with_name(stem.name + suffix)  # not with_suffix: a pack id may have dots


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _docs_sha256(table: pa.Table) -> str:
    """The sha256 of the document rows themselves, whatever bytes parquet stores them in: one JSON array a line."""
    digest = hashlib.sha256()
    for row in table.to_pylist():
        digest.update(_canonical([row[name] for name in DOCS_SCHEMA.names]) + b"\n")
    return digest.hexdigest()


def _info(stem: Path, manifest: Mapping) -> ShardInfo:
    """The shard at ``stem`` with this manifest."""
    fields = ("pack_id", "lane", "split", "slice", "token_count", "doc_count", "tokenizer_sha256")
    identity = hashlib.sha256(_canonical({name: manifest[name] for name in _IDENTITY})).hexdigest()
    return ShardInfo(stem=stem, manifest_sha256=identity, **{name: manifest[name] for name in fields})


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
        table = pa.table(rows, schema=DOCS_SCHEMA)
        pq.write_table(table, docs_tmp)
        manifest = {
            "schema": SCHEMA, "pack_id": pack_id, "lane": lane, "split": split, "slice": slice_name,
            "tokenizer_sha256": tokenizer_sha256, "vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
            "eos_id": eos, "token_count": offsets[-1], "doc_count": len(offsets) - 1, "skipped_empty": skipped,
            "bin_sha256": digest.hexdigest(), "docs_sha256": _docs_sha256(table), "sources": sources,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        finals[-1].unlink(missing_ok=True)  # never an older manifest over newer files
        for tmp, final in zip(tmps, finals, strict=True):
            os.replace(tmp, final)
    finally:
        for tmp in tmps:
            tmp.unlink(missing_ok=True)
    return _info(stem, manifest)


def open_shard(info: ShardInfo) -> tuple[np.memmap, np.ndarray]:
    """The shard's tokens, mapped from disk, and the offset at which each document starts (and the last one ends)."""
    offsets = np.load(_file(info.stem, ".idx.npy"))
    tokens = np.memmap(_file(info.stem, ".bin"), dtype="<u2", mode="r")
    found = (len(offsets) - 1, int(offsets[-1]), len(tokens))
    if found != (info.doc_count, info.token_count, info.token_count):
        raise ValueError(f"{info.stem}: does not match its manifest: {found[0]} documents, {found[1]} tokens in the "
                         f"index and {found[2]} in the .bin, not {info.doc_count} and {info.token_count}")
    return tokens, offsets


def verify_shard(info: ShardInfo) -> None:
    """Read the whole shard and raise ``ValueError`` if it is not the one ``info`` names: ``open_shard``'s sizes, the
    manifest, the sha256 of the ``.bin``, the document rows and the offsets between documents. Reading a shard does
    not do this by itself; call it on files that were copied or uploaded.
    """
    manifest = json.loads(_file(info.stem, ".json").read_bytes())
    if _info(info.stem, manifest) != info:
        raise ValueError(f"{info.stem}: the manifest is not the one this shard was found with")
    _, offsets = open_shard(info)
    with _file(info.stem, ".bin").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != manifest["bin_sha256"]:
            raise ValueError(f"{info.stem}: the .bin does not have the manifest's bin_sha256")
    table = pq.read_table(_file(info.stem, ".docs.parquet"))
    if table.num_rows != info.doc_count or _docs_sha256(table) != manifest["docs_sha256"]:
        raise ValueError(f"{info.stem}: the docs rows ({table.num_rows}) are not those of the manifest "
                         f"({info.doc_count}, docs_sha256)")
    if not np.array_equal(np.diff(offsets), table["n_tokens"].to_numpy()) or offsets[0] != 0:
        raise ValueError(f"{info.stem}: the offsets in .idx.npy do not follow the documents' n_tokens")


def discover_shards(root: Path, split: str, tokenizer_sha256: str) -> list[ShardInfo]:
    """The shards of ``split`` anywhere under ``root``, sorted by name. Other JSON files are passed over.

    A shard of another tokenizer, a name used twice, a missing file and a ``.bin`` without its manifest are errors.
    """
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not one of {SPLITS}")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root}: no such folder of shards")
    for path in sorted(root.rglob("*.bin")):  # whatever its split: that is in the manifest it does not have
        manifest_path = path.with_name(path.name.removesuffix(".bin") + ".json")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{path}: there is no {manifest_path.name} beside it, as after an interrupted "
                                    f"build; build the shard again or delete its files")
    found: dict[str, ShardInfo] = {}
    for path in sorted(root.rglob("*.json")):
        manifest = json.loads(path.read_bytes())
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
        found[name] = _info(path.with_name(name), manifest)
    return [found[name] for name in sorted(found)]


def shard_set_sha256(shards: list[ShardInfo]) -> str:
    """One sha256 for a set of shards: that of the sorted lines ``"<name> <manifest_sha256>"``."""
    lines = sorted(f"{info.stem.name} {info.manifest_sha256}\n" for info in shards)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()

"""Fetchers for the E6 sources that ``bda.fetch.sample`` cannot read as they are.

``hf_file_subset`` reads a few files of a large repo, ``hplt_sample`` reads HPLT 3.0 from its own server,
``pmindia_documents`` turns PMIndia's aligned pairs into documents and ``indian_english_docs`` draws FineWeb's pages
on ``.in`` hosts. The samples have the columns, the manifest and the atomic write of ``bda.fetch.sample``.
"""

import glob
import hashlib
import io
import json
import random
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from typing import BinaryIO

import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfFileSystem

from bda.atlas.registry import Source
from bda.fetch.sample import _parquet_rows, document, documents, write_sample
from bda.filters.e5 import india_host
from bda.proxy.pools import spread

_SUBSET_BATCH_ROWS = 64  # Sansad's documents are hundreds of kilobytes: a small batch stops the download sooner

_HTTP_TIMEOUT = 120  # seconds without a byte
HPLT_MAP = "https://data.hplt-project.org/three/sorted/{lang}.map"
# our code to HPLT's (the registry's lang_codes)
HPLT_CODES = {"hi": "hin_Deva", "bn": "ben_Beng", "mr": "mar_Deva", "te": "tel_Telu", "ta": "tam_Taml",
              "gu": "guj_Gujr", "ur": "urd_Arab", "kn": "kan_Knda", "or": "ory_Orya", "ml": "mal_Mlym",
              "pa": "pan_Guru", "as": "asm_Beng"}

# E5 drew its English slices from these files (experiments/E5/slices.yaml): the first ``E5_INTERLEAVE`` of the sorted
# list shuffled with ``E5_SEED``. It scanned about 516,000 rows of them, far less than the four files hold.
FINEWEB = {"hf_id": "HuggingFaceFW/fineweb", "revision": "9bb295ddab0e05d785b879661af7260fed5140fc",
           "files": "sample/10BT/*.parquet"}
E5_SEED = 1234
E5_INTERLEAVE = 4
# characters per token of the proxy tokenizer on E5's en_indian documents (measured, 2026-12-25)
INDIAN_ENGLISH_CHARS_PER_TOKEN = 4.05


def _repo_files(hf_id: str, revision: str, pattern: str, root: str | None = None) -> list[str]:
    """The files matching ``pattern`` in the repo at ``revision``, or under ``root`` (a local copy, for tests), sorted:
    names inside the repo. An absolute ``pattern`` is a local glob and gives paths."""
    if Path(pattern).is_absolute():
        found = glob.glob(pattern)
    elif root is not None:
        found = [path.relative_to(root).as_posix() for path in Path(root).glob(pattern)]
    else:
        prefix = f"datasets/{hf_id}@{revision}/"
        found = [path.removeprefix(prefix) for path in HfFileSystem().glob(prefix + pattern)]
    if not found:
        raise FileNotFoundError(f"no files match {pattern!r} in {hf_id}@{revision}")
    return sorted(found)


def _file_path(hf_id: str, revision: str, name: str, root: str | None = None) -> str:
    if Path(name).is_absolute():
        return name
    return str(Path(root) / name) if root is not None else f"hf://datasets/{hf_id}@{revision}/{name}"


def _round_robin(streams: list[Iterator]) -> Iterator:
    """One item of each stream in turn, until all are spent."""
    while streams:
        for stream in list(streams):
            if (item := next(stream, None)) is None:
                streams.remove(stream)
            else:
                yield item


def hf_file_subset(
    src: Source, out_dir: Path, *, files: int, lang: str | None, max_chars: int, seed: int = 1234
) -> Path:
    """Sample ``files`` parquet files of the source's repo, ``pools.spread`` over the sorted list of the files its
    ``data_files`` glob matches at the pinned revision; write ``<out_dir>/<id>[.<lang>].parquet``.

    With ``lang``, only the rows whose ``lang_field`` says so are kept (``lang_values``). The files give a row each in
    turn (in an order set by ``seed``), so the cap on characters does not stop inside the first file; only those files
    are read.
    """
    sample = src.sample
    if lang is not None and not sample.get("lang_field"):
        raise ValueError(f"{src.id}: cannot sample lang {lang!r}: no lang_field")
    if lang is not None and "lang_values" in sample and lang not in sample["lang_values"]:
        raise ValueError(f"{src.id}: no lang_field value for lang {lang!r} in lang_values")
    pattern, revision = sample["data_files"], sample["revision"]
    listed = _repo_files(src.hf_id, revision, pattern)
    chosen = spread(listed, min(files, len(listed)))
    local = Path(pattern).is_absolute()
    field = sample.get("lang_field") if lang is not None else None
    value = sample.get("lang_values", {}).get(lang, lang)
    columns = (sample["text_field"], *([field] if field else []))

    def read(name: str) -> Iterator[dict]:
        for row in _parquet_rows([_file_path(src.hf_id, revision, name)], columns, _SUBSET_BATCH_ROWS):
            if field is None or row[field] == value:
                yield row

    order = list(chosen)
    random.Random(seed).shuffle(order)
    rows = _round_robin([read(name) for name in order])

    def record() -> dict:
        return {
            "source_id": src.id,
            "hf_id": src.hf_id,
            "revision": None if local else revision,
            # manifests are committed, so a local file is recorded by name only
            "files": [Path(name).name if local else name for name in chosen],
            "files_listed": len(listed),
            "reader": "parquet-rows/1",
            "lang": lang,
            "max_chars": max_chars,
            "seed": seed,
        }

    stem = src.id if lang is None else f"{src.id}.{lang}"
    picked = documents(rows, src.id, sample["text_field"], lang, max_chars)
    return write_sample(out_dir, stem, picked, record, what=f"{src.id}: sampling files of {src.hf_id} (lang {lang!r})")


def _open_url(url: str) -> BinaryIO:
    """A binary stream of an http(s) URL or of a local file (tests). The standard library's, because fsspec's http
    filesystem needs aiohttp, which the project does not depend on."""
    if url.startswith(("http://", "https://")):
        return urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT)
    return Path(url).open("rb")


def _zst_lines(url: str) -> Iterator[dict]:
    """The JSON lines of a ``.jsonl.zst`` file, streamed: an early stop leaves the rest unfetched."""
    with _open_url(url) as raw, zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8"):
            yield json.loads(line)


def hplt_sample(
    lang3_script: str,
    out_dir: Path,
    *,
    shards: int = 8,
    max_chars: int,
    seed: int = 1234,
    map_url: str | None = None,
) -> Path:
    """Sample HPLT 3.0 for one language (``hin_Deva``); write ``<out_dir>/hplt-3.<lang>.parquet``.

    The language's ``.map`` lists its files, sorted by quality bin; ``shards`` of them, ``pools.spread`` over the list
    (all of them if it is shorter: our languages have six), so not only the best bin is kept. Each gives an equal share
    of ``max_chars``, what one leaves going to the later ones, in an order set by ``seed``; a file is read only as far
    as its share. The manifest records the map's sha256 and the files. ``map_url`` overrides the server's (tests).
    """
    url = map_url or HPLT_MAP.format(lang=lang3_script)
    with _open_url(url) as file:
        data = file.read()
    listed = [line.strip() for line in data.decode("utf-8").splitlines() if line.strip()]
    if not listed:
        raise ValueError(f"{url}: the map lists no files")
    chosen = spread(listed, min(shards, len(listed)))
    order = list(chosen)
    random.Random(seed).shuffle(order)
    lang = next((ours for ours, theirs in HPLT_CODES.items() if theirs == lang3_script), lang3_script)

    def rows() -> Iterator[dict]:
        used = 0
        for number, shard in enumerate(order):
            share = (max_chars - used) // (len(order) - number)
            for row in documents(_zst_lines(shard), "hplt-3", "text", lang, share):
                used += len(row["text"])
                yield row

    def record() -> dict:
        return {
            "source_id": "hplt-3",
            "map_url": url if map_url is None else Path(url).name,
            "map_sha256": hashlib.sha256(data).hexdigest(),
            "files": [shard if map_url is None else Path(shard).name for shard in chosen],
            "files_listed": len(listed),
            "reader": "jsonl-zst/1",
            "lang": lang,
            "max_chars": max_chars,
            "seed": seed,
        }

    return write_sample(out_dir, f"hplt-3.{lang}", rows(), record, what=f"hplt-3: sampling {lang3_script}")


def _nfc_side(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def pmindia_documents(tsv: Path, lang: str, *, pairs_per_doc: int = 32) -> Iterator[tuple[str, str]]:
    """PMIndia's aligned pairs as ``(doc_id, text)`` documents: each pair is two lines, English then ``lang``, and
    ``pairs_per_doc`` consecutive pairs make a document. ``tsv`` is ``pmindia.v1.<lang>-en.tsv``, whose lines are
    ``English<TAB>lang`` with no header; a line without two non-empty sides is passed over.
    """

    def pairs() -> Iterator[tuple[str, str]]:
        checked = False
        with Path(tsv).open(encoding="utf-8", newline="\n") as file:
            for line in file:
                fields = line.split("\t")
                if len(fields) != 2:
                    continue
                english, other = map(_nfc_side, fields)
                if not english or not other:
                    continue
                if not checked and other.isascii():
                    raise ValueError(f"{lang}: the second column of {Path(tsv).name} is not in an Indic script")
                checked = True
                yield english, other

    for group in batched(pairs(), pairs_per_doc):
        text = "\n".join(f"{english}\n{other}" for english, other in group)
        yield document("pmindia", text, lang)["doc_id"], text


def e5_files(names: list[str]) -> list[str]:
    """The files of the sorted list ``names`` that E5 drew its English slices from."""
    shuffled = list(names)
    random.Random(E5_SEED).shuffle(shuffled)
    return shuffled[:E5_INTERLEAVE]


def e5_english_ids(slices: Path, spare_ids: Path) -> set[str]:
    """The doc ids of E5's ``en_global`` and ``en_indian`` slices and of their spare documents."""
    listed = json.loads(Path(spare_ids).read_text(encoding="utf-8"))
    ids: set[str] = set()
    for name in ("en_global", "en_indian"):
        ids |= set(pq.read_table(Path(slices) / f"{name}.parquet", columns=["doc_id"])["doc_id"].to_pylist())
        ids |= set(listed[name])
    return ids


def indian_english_docs(
    out_dir: Path,
    *,
    exclude_ids: set[str],
    tokens: int,
    seed: int = 4321,
    block: dict = FINEWEB,
    chars_per_token: float = INDIAN_ENGLISH_CHARS_PER_TOKEN,
) -> Path:
    """FineWeb pages on ``.in`` hosts (E5's ``india_host``) until they hold about ``tokens`` proxy tokens
    (``chars_per_token`` of characters each); write ``<out_dir>/indian-english-slice.en.parquet``.

    The files are those of FineWeb that E5 did not read (``e5_files``), in an order set by ``seed``. Documents have
    E5's ids (source ``fineweb``), so ``exclude_ids`` (``e5_english_ids``) leaves E5's documents out; a text seen twice
    is taken once. If the files run out first the manifest's ``short_by_chars`` says by how much.
    """
    listed = _repo_files(block["hf_id"], block["revision"], block["files"], block.get("root"))
    order = sorted(set(listed) - set(e5_files(listed)))
    if not order:
        raise ValueError("indian-english-slice: E5 read every file: none left to draw from")
    random.Random(seed).shuffle(order)
    need = round(tokens * chars_per_token)
    stats: Counter = Counter()
    read: list[str] = []

    def rows() -> Iterator[dict]:
        seen: set[str] = set()
        for name in order:
            read.append(name)
            path = _file_path(block["hf_id"], block["revision"], name, block.get("root"))
            for row in _parquet_rows([path], ("text", "url")):
                stats["rows_scanned"] += 1
                if not india_host(row["url"]):
                    continue
                text = unicodedata.normalize("NFC", row["text"] or "")
                if not text.strip():
                    continue
                picked = document("fineweb", text, "en")
                if picked["doc_id"] in exclude_ids:
                    stats["excluded"] += 1
                elif picked["doc_id"] not in seen:
                    seen.add(picked["doc_id"])
                    stats["chars_taken"] += len(text)
                    yield picked
                    if stats["chars_taken"] >= need:
                        return

    def record() -> dict:
        return {
            "source_id": "fineweb",
            "hf_id": block["hf_id"],
            "revision": block["revision"],
            "files": read,
            "files_listed": len(listed),
            "reader": "parquet-rows/1",
            "lang": "en",
            "tokens_wanted": tokens,
            "chars_per_token": chars_per_token,
            "seed": seed,
            "rows_scanned": stats["rows_scanned"],
            "excluded": stats["excluded"],
            "short_by_chars": max(0, need - stats["chars_taken"]),
        }

    what = "indian-english-slice: drawing FineWeb .in pages"
    return write_sample(out_dir, "indian-english-slice.en", rows(), record, what=what)

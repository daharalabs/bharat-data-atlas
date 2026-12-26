"""Fetchers for the E6 sources that ``bda.fetch.sample`` cannot read as they are.

``hf_file_subset`` reads a few files of a large repo, ``hplt_sample`` reads HPLT 3.0 from its own server,
``pmindia_documents`` turns PMIndia's aligned pairs into documents and ``indian_english_docs`` draws FineWeb's pages
on ``.in`` hosts. The samples have the columns, the manifest and the atomic write of ``bda.fetch.sample``.
``fetch_bounded`` reads a URL with a cap on its bytes: for probes of a server and for whole small files, as
``pmindia_download`` does for PMIndia's TSVs.
"""

import glob
import hashlib
import http.client
import io
import json
import random
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Iterator
from itertools import batched, islice
from pathlib import Path
from typing import BinaryIO

import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfFileSystem

from bda.atlas.registry import Source
from bda.fetch.sample import _parquet_rows, document, documents, write_sample
from bda.filters.e5 import _file_rows, india_host
from bda.proxy.pools import spread

_SUBSET_BATCH_ROWS = 64  # Sansad's documents are hundreds of kilobytes: a small batch stops the download sooner

_HTTP_TIMEOUT = 120  # seconds without a byte
HPLT_SHARDS = 8  # files of a language's map read, evenly spread; ours have six
PMINDIA_MAX_BYTES = 100_000_000  # the 12 TSVs are about 160 MB together (estimate, 2026-12-25)
_MAP_MAX_BYTES = 1 << 20  # an HPLT map is a few hundred bytes
HPLT_MAP = "https://data.hplt-project.org/three/sorted/{lang}.map"
# our code to HPLT's (the registry's lang_codes)
HPLT_CODES = {"hi": "hin_Deva", "bn": "ben_Beng", "mr": "mar_Deva", "te": "tel_Telu", "ta": "tam_Taml",
              "gu": "guj_Gujr", "ur": "urd_Arab", "kn": "kan_Knda", "or": "ory_Orya", "ml": "mal_Mlym",
              "pa": "pan_Guru", "as": "asm_Beng"}
# sha256 of each language's map as read on 2026-12-25 (measured): HPLT has no revision, so a changed file list is refused
HPLT_MAP_SHA256 = {
    "hin_Deva": "0c9f42b94ae80ee3ec3d56556314dc8b7dc6154dc6fa4dd1a2df2839fdbdd536",
    "ben_Beng": "e6d7c8cbd1ed52b82d29689c75b2542e5bfebd87efa3ba910d5bba0b79a79a30",
    "mar_Deva": "5560418b707f95d052386109183222a3bc65e4aac05a4781f85b86fefffa4238",
    "tel_Telu": "897dc2148e443708053c2361175d813b85776180ed026680d40d7dbbc8afab7e",
    "tam_Taml": "3a23050afe444ff0c17edb4e1fcdb5e683597f1105da28c6bdf083ce4f9344a9",
    "guj_Gujr": "cb19f7b9701f5e9cee5d3b831b35aa2729b0a19760fe51b69b55639df726e380",
    "urd_Arab": "55a68cfa25116f97dc9b9de2ca4df024624c503cc30b537e1c5cdc2482eb3f3b",
    "kan_Knda": "7b2559622720e430851434ae6d766f0d7b338c291ec2ea870e4f1c6270313d1d",
    "ory_Orya": "98cce8cad4957072d54695e8da1b0e058097468fdf510100f2d270e8f4cf0e83",
    "mal_Mlym": "1a17c4abd7d6c2ea9d231071a4a02465cdc942ce8758dd6b253d8cde46f736e7",
    "pan_Guru": "d9a7a9cd3d781fc3b749f9f5670a6c2cff4df24bdd5ae342803226b4f50a423f",
    "asm_Beng": "9691064d9af38947b4737e3a63f58e753bc7da7ac6b7f3d111638904a04e85b7",
}

# R-M4-4: a Sansad row labelled en+hi holds Hindi, and the Indic lane is the point, so it counts as hi
MIXED_LANGS = {"en+hi": "hi"}

# E5 drew its English slices from these files (experiments/E5/slices.yaml): the first ``E5_INTERLEAVE`` of the sorted
# list shuffled with ``E5_SEED``. It scanned about 516,000 rows of them, far less than the four files hold.
FINEWEB = {"hf_id": "HuggingFaceFW/fineweb", "revision": "9bb295ddab0e05d785b879661af7260fed5140fc",
           "files": "sample/10BT/*.parquet"}
E5_SEED = 1234
E5_INTERLEAVE = 4
INDIAN_ENGLISH_SEED = 4321
# characters per token of the proxy tokenizer on E5's en_indian documents (measured, 2026-12-25)
INDIAN_ENGLISH_CHARS_PER_TOKEN = 4.05
# compressed bytes of parquet column chunks: about 9.5 GB is expected at 1.5 x the need (estimate, 2026-12-25)
INDIAN_ENGLISH_MAX_BYTES = 12_000_000_000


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

    A source with a ``lang_field`` gives every row its language, with or without ``lang`` (the source's own mix):
    ``lang_values`` maps its values back to ours and ``MIXED_LANGS`` says where a row of two goes. With ``lang``, only
    the rows of that language are kept. The files give a row each in turn (in an order set by ``seed``), so the cap on
    characters does not stop inside the first file; only those files are read.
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
    field = sample.get("lang_field")
    ours = {value: code for code, value in sample.get("lang_values", {}).items()}
    columns = (sample["text_field"], *([field] if field else []))

    def row_lang(row: dict) -> str | None:
        return MIXED_LANGS.get(row[field], ours.get(row[field], row[field]))

    def read(name: str) -> Iterator[dict]:
        for row in _parquet_rows([_file_path(src.hf_id, revision, name)], columns, _SUBSET_BATCH_ROWS):
            if lang is None or row_lang(row) == lang:
                yield row

    order = list(chosen)
    random.Random(seed).shuffle(order)
    rows = _round_robin([read(name) for name in order])
    stats: dict = {}

    def record() -> dict:
        return {
            "source_id": src.id,
            "hf_id": src.hf_id,
            "revision": None if local else revision,
            # manifests are committed, so a local file is recorded by name only
            "data_files": Path(pattern).name if local else pattern,
            "files": [Path(name).name if local else name for name in chosen],
            "files_wanted": files,
            "files_listed": len(listed),
            "reader": "parquet-rows/1",
            "lang": lang,
            "max_chars": max_chars,
            "seed": seed,
            "capped": stats.get("capped", False),
        }

    stem = src.id if lang is None else f"{src.id}.{lang}"
    lang_of = row_lang if field else None
    picked = documents(rows, src.id, sample["text_field"], lang, max_chars, lang_of=lang_of, stats=stats)
    return write_sample(out_dir, stem, picked, record, what=f"{src.id}: sampling files of {src.hf_id} (lang {lang!r})")


def _open_url(url: str) -> BinaryIO:
    """A binary stream of an http(s) URL or of a local file (tests). The standard library's, because fsspec's http
    filesystem needs aiohttp, which the project does not depend on."""
    if url.startswith(("http://", "https://")):
        return urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT)
    return Path(url).open("rb")


def fetch_bounded(url: str, max_bytes: int, *, prefix: bool = False) -> bytes:
    """The bytes of an http(s) URL or a local file, never more than ``max_bytes`` of them read.

    A whole file: a ``Content-Length`` over the cap is refused before anything is read, and so is a body that turns out
    longer than the cap or shorter than its ``Content-Length``. With ``prefix``, its first ``max_bytes`` by a Range
    request: a server that answers 200 instead of 206 would send everything, and is refused unread.
    """
    if not url.startswith(("http://", "https://")):
        with Path(url).open("rb") as file:
            data = file.read(max_bytes if prefix else max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"{url}: more than {max_bytes:,} bytes")
        return data
    headers = {"Range": f"bytes=0-{max_bytes - 1}"} if prefix else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=_HTTP_TIMEOUT) as response:
        if prefix:
            if response.status != 206:
                raise ValueError(f"{url}: a Range request got status {response.status}, not 206")
            return response.read(max_bytes)
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > max_bytes:
            raise ValueError(f"{url}: Content-Length {int(length):,} is over the cap of {max_bytes:,} bytes")
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{url}: more than {max_bytes:,} bytes")
    if length is not None and len(data) < int(length):
        raise ValueError(f"{url}: truncated: {len(data):,} of {int(length):,} bytes")
    return data


class _Counted:
    """A binary stream that counts what was read of it."""

    def __init__(self, raw: BinaryIO):
        self.raw, self.count = raw, 0

    def read(self, size: int = -1) -> bytes:
        data = self.raw.read(size)
        self.count += len(data)
        return data


def _zst_lines(url: str) -> Iterator[dict]:
    """The JSON lines of a ``.jsonl.zst`` file, streamed: an early stop leaves the rest unfetched. A response with no
    line at all is an error, and so is one read to its end that brought less than its ``Content-Length``: a cut stream,
    which ``http.client`` would end without saying so.
    """
    empty = True
    with _open_url(url) as raw:
        counted = _Counted(raw)
        with zstandard.ZstdDecompressor().stream_reader(counted, read_across_frames=True) as stream:
            for line in io.TextIOWrapper(stream, encoding="utf-8"):
                empty = False
                yield json.loads(line)
        length = raw.headers.get("Content-Length") if hasattr(raw, "headers") else None
        if length is not None and counted.count < int(length):
            raise ValueError(f"{url}: cut stream: {counted.count:,} of {int(length):,} bytes")
    if empty:
        raise ValueError(f"{url}: empty response")


# what a stream that was cut raises: a short line, a zstd frame, the connection
_CUT_ERRORS = (ValueError, OSError, zstandard.ZstdError, http.client.HTTPException)


def _hplt_read(shard: str, lang: str, share: int, skip: int) -> tuple[list[dict], bool, int]:
    """``(documents, capped, tries)`` of one file, from its document ``skip`` on, up to ``share`` characters. A file
    that fails or ends before its share is read once more (a stream can be cut); the second reading is the one kept,
    and its error is raised.
    """
    for tries in (1, 2):
        stats: dict = {}
        rows = (row for row in _zst_lines(shard) if (row["text"] or "").strip())
        try:
            taken = list(documents(islice(rows, skip, None), "hplt-3", "text", lang, share, stats=stats))
        except _CUT_ERRORS:
            if tries == 2:
                raise
            continue
        if stats.get("capped") or tries == 2:
            break
    return taken, stats.get("capped", False), tries


def hplt_sample(
    lang3_script: str,
    out_dir: Path,
    *,
    shards: int = HPLT_SHARDS,
    max_chars: int,
    seed: int = 1234,
    map_url: str | None = None,
    map_sha256: str | None = None,
) -> Path:
    """Sample HPLT 3.0 for one language (``hin_Deva``); write ``<out_dir>/hplt-3.<lang>.parquet``.

    The language's ``.map`` lists its files, sorted by quality bin; ``shards`` of them, ``pools.spread`` over the list
    (all of them if it is shorter: our languages have six), so not only the best bin is kept. Each gives an equal share
    of ``max_chars``, what one leaves going to the later ones, in an order set by ``seed``; a file is read only as far
    as its share. The server's map must be the pinned one (``HPLT_MAP_SHA256``).

    A file that ends before its share is read twice (``_hplt_read``): a share that stops before the next document is
    not short, a file that ran out is. What the later files cannot make up, because the last one ran out, is drawn from
    one more file at a time, in the seeded order: those not chosen first, then those that stopped at their share, read
    on from there (ruling R-M4-13). The manifest records each reading (``shards``), the files in the order they were
    used (``shards_used``), each file that ran out and what made it up (``replacements``) and ``short_by_chars``, what
    ``max_chars`` was not filled by when no file could make it up.
    ``map_url`` overrides the server's map (tests), and is then checked only against a ``map_sha256`` passed with it.
    """
    url = map_url or HPLT_MAP.format(lang=lang3_script)
    if map_sha256 is None and map_url is None:
        if lang3_script not in HPLT_MAP_SHA256:
            raise ValueError(f"{lang3_script}: no pinned map sha256 (HPLT_MAP_SHA256)")
        map_sha256 = HPLT_MAP_SHA256[lang3_script]
    data = fetch_bounded(url, _MAP_MAX_BYTES)
    digest = hashlib.sha256(data).hexdigest()
    if map_sha256 is not None and digest != map_sha256:
        raise ValueError(f"{url}: the map's sha256 is {digest}, not the pinned {map_sha256}")
    listed = [line.strip() for line in data.decode("utf-8").splitlines() if line.strip()]
    if not listed:
        raise ValueError(f"{url}: the map lists no files")
    chosen = spread(listed, min(shards, len(listed)))
    order, unread = list(chosen), [shard for shard in listed if shard not in chosen]
    for files in (order, unread):
        random.Random(seed).shuffle(files)
    lang = next((ours for ours, theirs in HPLT_CODES.items() if theirs == lang3_script), lang3_script)

    def name(shard: str) -> str:
        return shard if map_url is None else Path(shard).name

    per_shard: list[dict] = []
    taken_rows: Counter = Counter()  # by file: where to read on from
    left = {"chars": max_chars, "capped": True}

    def read(shard: str, share: int) -> list[dict]:
        rows, capped, tries = _hplt_read(shard, lang, share, taken_rows[shard])
        chars = sum(len(row["text"]) for row in rows)
        per_shard.append({"file": name(shard), "rows": len(rows), "chars": chars,
                          "short_by_chars": 0 if capped else share - chars, "tries": tries})
        taken_rows[shard] += len(rows)
        left["chars"] -= chars
        left["capped"] = capped
        return rows

    def rows() -> Iterator[dict]:
        capped: list[str] = []
        for number, shard in enumerate(order):
            yield from read(shard, left["chars"] // (len(order) - number))
            if left["capped"]:
                capped.append(shard)
        for shard in [*unread, *capped]:  # only when the last file ran out
            if left["capped"] or not left["chars"]:
                return
            yield from read(shard, left["chars"])

    def record() -> dict:
        short = 0 if left["capped"] else left["chars"]
        return {
            "source_id": "hplt-3",
            "map_url": url if map_url is None else Path(url).name,
            "map_sha256": digest,
            "files": [name(shard) for shard in chosen],
            "files_wanted": shards,
            "files_listed": len(listed),
            "reader": "jsonl-zst/1",
            "lang": lang,
            "max_chars": max_chars,
            "shards": per_shard,
            "shards_used": [entry["file"] for entry in per_shard],
            "replacements": [
                {"file": entry["file"], "short_by_chars": entry["short_by_chars"],
                 "reason": "the file ran out (read twice)",
                 "made_up_by": [] if short else [later["file"] for later in per_shard[number + 1:] if later["rows"]]}
                for number, entry in enumerate(per_shard) if entry["short_by_chars"]],
            "short_by_chars": short,
            "seed": seed,
        }

    return write_sample(out_dir, f"hplt-3.{lang}", rows(), record, what=f"hplt-3: sampling {lang3_script}")


def pmindia_download(url: str, out_dir: Path, *, max_bytes: int = PMINDIA_MAX_BYTES) -> tuple[Path, dict]:
    """Download one of PMIndia's TSVs into ``out_dir`` (``fetch_bounded``); return its path and its record (url, bytes,
    sha256), which is kept beside it. A file that is there with its recorded sha256 is not fetched again. The server
    has no revision to pin, so the sha256 is what says which file a pool was built from.
    """
    path = Path(out_dir) / url.rsplit("/", 1)[-1]
    kept = path.with_name(f"{path.name}.manifest.json")
    recorded = url if url.startswith(("http://", "https://")) else path.name  # no local paths in records
    if path.is_file() and kept.is_file():
        record = json.loads(kept.read_text(encoding="utf-8"))
        if record["url"] == recorded and record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest():
            return path, record
    data = fetch_bounded(url, max_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    record = {"source_id": "pmindia", "url": recorded, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    kept.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path, record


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


def ids_sha256(ids: set[str]) -> str:
    """One sha256 for a set of doc ids: what a manifest records of the ids a draw left out."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def indian_english_docs(
    out_dir: Path,
    *,
    exclude_ids: set[str],
    tokens: int,
    seed: int = INDIAN_ENGLISH_SEED,
    block: dict = FINEWEB,
    chars_per_token: float = INDIAN_ENGLISH_CHARS_PER_TOKEN,
    max_bytes: int = INDIAN_ENGLISH_MAX_BYTES,
) -> Path:
    """FineWeb pages on ``.in`` hosts (E5's ``india_host``) until they hold about ``tokens`` proxy tokens
    (``chars_per_token`` of characters each); write ``<out_dir>/indian-english-slice.en.parquet``.

    The files are those of FineWeb that E5 did not read (``e5_files``), in an order set by ``seed``. Documents have
    E5's ids (source ``fineweb``), so ``exclude_ids`` (``e5_english_ids``) leaves E5's documents out; a text seen twice
    is taken once. As in E5, reading stops once ``max_bytes`` of column chunks were opened (``bytes_read``). If that or
    the end of the files comes first, the manifest's ``short_by_chars`` says by how much.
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
            if stats["bytes_read"] >= max_bytes:
                return
            read.append(name)
            path = _file_path(block["hf_id"], block["revision"], name, block.get("root"))
            for row in _file_rows(path, ["text", "url"], stats):
                stats["rows_scanned"] += 1
                text = unicodedata.normalize("NFC", row["text"] or "") if india_host(row["url"]) else ""
                if text.strip():
                    picked = document("fineweb", text, "en")
                    if picked["doc_id"] in exclude_ids:
                        stats["excluded"] += 1
                    elif picked["doc_id"] not in seen:
                        seen.add(picked["doc_id"])
                        stats["chars_taken"] += len(text)
                        yield picked
                        if stats["chars_taken"] >= need:
                            return
                if stats["bytes_read"] >= max_bytes:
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
            "max_bytes": max_bytes,
            "bytes_read": stats["bytes_read"],
            "exclude_ids_sha256": ids_sha256(exclude_ids),
            "rows_scanned": stats["rows_scanned"],
            "excluded": stats["excluded"],
            "short_by_chars": max(0, need - stats["chars_taken"]),
        }

    what = "indian-english-slice: drawing FineWeb .in pages"
    return write_sample(out_dir, "indian-english-slice.en", rows(), record, what=what)

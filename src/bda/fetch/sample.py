"""Stream a text sample of one registry source to parquet, with a manifest of where it came from.

``<out_dir>/<id>[.<lang>].parquet`` and ``<id>[.<lang>].manifest.json`` are both written to ``*.tmp`` files first. Then
any older parquet is removed, the manifest is renamed into place, and the parquet is renamed last. So a parquet file
never exists without the manifest that describes it; an interrupted run can leave a manifest alone.

Sampling is deterministic but not uniform over the split. ``.shuffle`` of ``datasets`` puts the files in an order set by
``seed``, splits that list into up to 10 groups, takes rows from the groups in turn, each file read from its start, and
passes them through a 10,000-row buffer (``SHUFFLE_BUFFER``). A sample much smaller than the split therefore comes from
the starts of a few files. The groups are read on Python threads that ``datasets`` starts.

The manifest's ``reader`` names what decoded the rows (``parquet-rows/1``, ``text-lines/1`` or ``datasets-<version>``);
the number goes up when a change could make the same settings draw different documents.

A ``data_files`` path may hold ``{lang}``, filled with the language (or its ``lang_codes`` value); such a source is
sampled one language at a time. A block with ``fetch: hplt`` or ``pmindia`` is read by ``bda.fetch.extra``.

``lang_values`` maps our language code to the value the dataset's ``lang_field`` uses (``hi`` to ``Hindi``), and
``shuffle_buffer`` lowers the number of rows held for shuffling when rows are long; the manifest records it. A sample
block's ``shuffle_buffer`` is the source's own: the default for it, and a smaller one is refused (a file sorted by year
must be shuffled whole).

``datasets`` finds the files and shuffles the stream, but parquet rows are read here, with
``ParquetFile.iter_batches(use_threads=False, pre_buffer=False)``. The ``datasets`` parquet reader reads on pyarrow's
background threads, and after an early stop on a Hub file Python hung at exit.
"""

import hashlib
import io
import json
import os
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

import datasets
import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import IterableDataset, load_dataset_builder
from datasets.packaged_modules.parquet.parquet import ParquetConfig
from datasets.packaged_modules.text.text import TextConfig
from huggingface_hub import HfApi

from bda.atlas.registry import COMMIT, LANG_TEMPLATE, URL_FETCHERS, Source, templated

# Documents held to shuffle the stream. This many are fetched before the first one comes out.
SHUFFLE_BUFFER = 10_000
SCHEMA = pa.schema([(name, pa.string()) for name in ("doc_id", "text", "source_id", "lang")])
_BATCH_ROWS = 1_000  # rows read or written at a time
_READ_BUFFER = 1 << 20  # bytes; without it a whole column chunk is fetched before its first row
_JSON_FILE = re.compile(r"\.jsonl?(\.(gz|zst))?$")  # data_files of this kind are read by the json builder, others as parquet


def _in_repo(entry: str) -> bool:
    """A ``data_files`` entry is a path inside the source's repo unless it is a URL or an absolute local path."""
    return "://" not in entry and not Path(entry).is_absolute()


def _parquet_rows(paths: list[str], columns: tuple[str, ...], batch_rows: int = _BATCH_ROWS) -> Iterator[dict]:
    """Yield the rows of the parquet files, without pyarrow's background threads."""
    for path in paths:
        with fsspec.open(path, "rb") as file:
            parquet = pq.ParquetFile(file, pre_buffer=False, buffer_size=_READ_BUFFER)
            for batch in parquet.iter_batches(batch_rows, columns=list(columns), use_threads=False):
                yield from batch.to_pylist()


def _text_rows(paths: list[str]) -> Iterator[dict]:
    """Yield the lines of plain-text files. A byte that is not UTF-8 becomes U+FFFD instead of ending the sample.

    ``datasets``' text reader drops ``encoding_errors`` for files on the Hub, so the lines are decoded here.
    """
    for path in paths:
        with fsspec.open(path, "rb") as file:
            for line in io.TextIOWrapper(file, encoding="utf-8", errors="replace"):
                yield {"text": line.rstrip("\n")}


def _open_stream(
    src: Source, config: str | None, split: str, columns: tuple[str, ...]
) -> tuple[IterableDataset, str | None, list[str], str]:
    """Return the stream, the repo commit it is pinned to (None if nothing comes from the repo), its files and the
    name of the reader that decodes them."""
    data_files = src.sample.get("data_files")
    entries = [data_files] if isinstance(data_files, str) else list(data_files or [])
    revision = None
    if not entries or any(map(_in_repo, entries)):
        revision = src.sample.get("revision") or HfApi().dataset_info(src.hf_id).sha
    root = f"hf://datasets/{src.hf_id}@{revision}/"
    if entries:
        paths = [root + entry if _in_repo(entry) else entry for entry in entries]
        kind = "json" if all(map(_JSON_FILE.search, entries)) else "parquet"
        builder = load_dataset_builder(kind, data_files={split: paths})
        # manifests are committed, so a local file is recorded by name only
        files = [Path(e).name if Path(e).is_absolute() else e for e in entries]
    else:
        builder = load_dataset_builder(src.hf_id, config, revision=revision)
        files = [file.removeprefix(root) for file in builder.config.data_files[split]]
    if isinstance(builder.config, TextConfig):
        kwargs = {"paths": list(builder.config.data_files[split])}
        return IterableDataset.from_generator(_text_rows, gen_kwargs=kwargs), revision, files, "text-lines/1"
    if isinstance(builder.config, ParquetConfig):
        # the file list is what .shuffle() reorders; a tuple is passed through whole
        kwargs = {"paths": list(builder.config.data_files[split]), "columns": columns}
        return IterableDataset.from_generator(_parquet_rows, gen_kwargs=kwargs), revision, files, "parquet-rows/1"
    return builder.as_streaming_dataset(split=split), revision, files, f"datasets-{datasets.__version__}"


def _for_lang(src: Source, lang: str | None) -> Source:
    """``src`` with the ``{lang}`` template of its ``data_files`` filled in; ``src`` itself if it has none."""
    if not templated(src.sample.get("data_files")):
        return src
    if lang is None:
        raise ValueError(f"{src.id}: needs a lang: its data_files are one per language")
    codes = src.sample.get("lang_codes")
    if lang not in (codes if codes is not None else src.languages):
        raise ValueError(f"{src.id}: no data file for lang {lang!r}")
    code = codes[lang] if codes else lang
    data_files = src.sample["data_files"]
    if isinstance(data_files, str):
        filled = data_files.replace(LANG_TEMPLATE, code)
    else:
        filled = [entry.replace(LANG_TEMPLATE, code) for entry in data_files]
    return replace(src, sample={**src.sample, "data_files": filled})


def _select(src: Source, lang: str | None) -> tuple[str | None, str, str | None]:
    """Return the config, the split and the field to filter on, so that only rows known to be in ``lang`` are read."""
    config, split = src.sample["config"], src.sample["split"]
    if lang is None or templated(src.sample.get("data_files")):  # a templated path holds one language only
        return config, split, None
    chosen = {}
    for key, mapping in (("config", "lang_configs"), ("split", "lang_splits")):
        if mapping in src.sample:
            if lang not in src.sample[mapping]:
                raise ValueError(f"{src.id}: no {key} for lang {lang!r} in {mapping}")
            chosen[key] = src.sample[mapping][lang]
    if chosen:
        return chosen.get("config", config), chosen.get("split", split), None
    if not src.sample.get("lang_field"):
        raise ValueError(f"{src.id}: cannot sample lang {lang!r}: no lang_configs, lang_splits or lang_field")
    if "lang_values" in src.sample and lang not in src.sample["lang_values"]:
        raise ValueError(f"{src.id}: no lang_field value for lang {lang!r} in lang_values")
    return config, split, src.sample["lang_field"]


def document(source_id: str, text: str, lang: str | None) -> dict:
    """One row of a sample: ``doc_id`` is the start of the sha256 of the source id, a NUL and the text."""
    doc_id = hashlib.sha256(f"{source_id}\x00{text}".encode()).hexdigest()[:16]
    return {"doc_id": doc_id, "text": text, "source_id": source_id, "lang": lang}


def documents(
    rows: Iterable[dict],
    source_id: str,
    text_field: str,
    lang: str | None,
    max_chars: int,
    max_docs: int | None = None,
    lang_of: Callable[[dict], str | None] | None = None,
    stats: dict | None = None,
) -> Iterator[dict]:
    """Yield NFC documents, skipping empty ones, until the next one would pass ``max_chars`` or ``max_docs`` is met.
    ``lang_of`` reads each row's language; without it they are all ``lang``. ``stats["capped"]`` is set when
    ``max_chars`` stopped it, so not set when the rows ran out."""
    chars = count = 0
    for row in rows:
        raw = row[text_field]
        text = "" if raw is None else unicodedata.normalize("NFC", raw)
        if not text.strip():
            continue
        chars += len(text)
        if chars > max_chars:
            if stats is not None:
                stats["capped"] = True
            return
        yield document(source_id, text, lang if lang_of is None else lang_of(row))
        count += 1
        if count == max_docs:
            return


def _write(path: Path, documents: Iterable[dict]) -> tuple[int, int]:
    """Write the documents to parquet a batch at a time. Return the numbers of rows and characters."""
    rows = chars = 0
    with pq.ParquetWriter(path, SCHEMA) as writer:
        for batch in batched(documents, _BATCH_ROWS):
            writer.write_table(pa.Table.from_pylist(list(batch), schema=SCHEMA))
            rows += len(batch)
            chars += sum(len(document["text"]) for document in batch)
    return rows, chars


def write_sample(
    out_dir: Path, stem: str, rows: Iterable[dict], record: Callable[[], dict], *, what: str
) -> Path:
    """Write ``rows`` (``document`` dicts, read lazily) to ``<out_dir>/<stem>.parquet`` with its manifest, atomically
    as the module says; return the parquet path. ``record`` is called once the rows are read, for the manifest's fields;
    rows, characters, the parquet's sha256 and the time are added. ``what`` names the draw in an error.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet, manifest = out_dir / f"{stem}.parquet", out_dir / f"{stem}.manifest.json"
    parquet_tmp, manifest_tmp = out_dir / f"{parquet.name}.tmp", out_dir / f"{manifest.name}.tmp"
    try:
        try:
            count, chars = _write(parquet_tmp, rows)
        except Exception as error:
            raise RuntimeError(f"{what} failed: {error!r}") from error
        if not count:
            raise RuntimeError(f"{what}: no documents sampled")  # bda.audit.run reads this
        with parquet_tmp.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        data = record() | {
            "rows": count,
            "chars": chars,
            "sha256": digest,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        manifest_tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        parquet.unlink(missing_ok=True)
        os.replace(manifest_tmp, manifest)
        os.replace(parquet_tmp, parquet)
    finally:
        parquet_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
    return parquet


def sample_source(
    src: Source,
    out_dir: Path,
    *,
    lang: str | None = None,
    max_chars: int = 200_000_000,
    seed: int = 1234,
    max_docs: int | None = None,
    shuffle_buffer: int | None = None,
) -> Path:
    """Sample one source into ``out_dir`` and return the parquet path.

    With ``lang``, the source's ``lang_configs`` picks the config and its ``lang_splits`` the split; with neither, its
    ``lang_field`` filters the rows; with none of the three, this raises ``ValueError``. Without ``lang``, the sample's
    ``config`` and ``split`` are used.

    ``data_files`` are parquet, or JSON lines (``.json``, ``.jsonl``, optionally gzipped). The sample's optional
    ``revision`` (a 40-hex commit sha, not a branch) pins the repo; without it the newest commit is used and recorded.
    Nothing is recorded when every file is a local path or a URL.

    The same source revision and arguments give the same sample. It is not uniform over the split: the files are put in
    a shuffled order set by ``seed``, rows are taken in turn from up to 10 groups of them, each file read from its
    start, and pass through a buffer of ``SHUFFLE_BUFFER`` (10,000) rows. Parquet rows are read here, not by
    ``datasets``, whose reader uses pyarrow's background threads: after an early stop on a Hub file, Python then hung at
    exit.
    """
    if src.sample is not None and src.sample.get("fetch") in URL_FETCHERS:
        raise ValueError(f"{src.id}: fetched by bda.fetch.extra ({src.sample['fetch']}), not sample_source")
    if src.sample is None or not src.hf_id:
        raise ValueError(f"{src.id}: needs a sample mapping and an hf_id")
    pinned = src.sample.get("revision")
    if pinned is not None and not COMMIT.fullmatch(pinned):
        raise ValueError(f"{src.id}: revision must be a 40-hex commit sha, not {pinned!r}")
    block_buffer = src.sample.get("shuffle_buffer")
    if block_buffer is not None and shuffle_buffer is not None and shuffle_buffer < block_buffer:
        raise ValueError(f"{src.id}: needs a shuffle_buffer of at least {block_buffer}, not {shuffle_buffer}")
    config, split, lang_field = _select(src, lang)
    filled = _for_lang(src, lang)
    buffer_size = shuffle_buffer if shuffle_buffer is not None else block_buffer or SHUFFLE_BUFFER
    stem = src.id if lang is None else f"{src.id}.{lang}"
    opened: dict = {}
    stats: dict = {}

    def rows() -> Iterator[dict]:
        columns = (src.sample["text_field"], *([lang_field] if lang_field else []))
        stream, opened["revision"], opened["files"], opened["reader"] = _open_stream(filled, config, split, columns)
        if lang_field:
            value = src.sample.get("lang_values", {}).get(lang, lang)
            stream = stream.filter(lambda row: row[lang_field] == value)
        stream = stream.shuffle(seed=seed, buffer_size=buffer_size)
        yield from documents(stream, src.id, src.sample["text_field"], lang, max_chars, max_docs, stats=stats)

    def record() -> dict:
        return {
            "source_id": src.id,
            "hf_id": src.hf_id,
            "revision": opened["revision"],
            "files": opened["files"],
            "reader": opened["reader"],
            "config": config,
            "split": split,
            "lang": lang,
            "max_chars": max_chars,
            "max_docs": max_docs,
            "shuffle_buffer": buffer_size,
            "seed": seed,
            "capped": stats.get("capped", False),
        }

    what = f"{src.id}: sampling {src.hf_id} (config {config!r}, split {split!r}, lang {lang!r})"
    return write_sample(out_dir, stem, rows(), record, what=what)


def read_sample(path: Path) -> pa.Table:
    return pq.read_table(path)

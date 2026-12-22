"""Stream a text sample of one registry source to parquet, with a manifest of where it came from.

``<out_dir>/<id>[.<lang>].parquet`` and ``<id>[.<lang>].manifest.json`` are both written to ``*.tmp`` files first. Then
any older parquet is removed, the manifest is renamed into place, and the parquet is renamed last. So a parquet file
never exists without the manifest that describes it; an interrupted run can leave a manifest alone.

``datasets`` finds the files and shuffles the stream, but parquet is read here, on the calling thread. Its own reader
uses pyarrow's background threads, and after an early stop on a Hub file they made Python hang at exit.
"""

import hashlib
import json
import os
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import IterableDataset, load_dataset_builder
from datasets.packaged_modules.parquet.parquet import ParquetConfig
from huggingface_hub import HfApi

from bda.atlas.registry import Source

# Documents held to shuffle the stream. This many are fetched before the first one comes out.
SHUFFLE_BUFFER = 10_000
SCHEMA = pa.schema([(name, pa.string()) for name in ("doc_id", "text", "source_id", "lang")])
_BATCH_ROWS = 1_000  # rows read or written at a time


def _in_repo(entry: str) -> bool:
    """A ``data_files`` entry is a path inside the source's repo unless it is a URL or an absolute local path."""
    return "://" not in entry and not Path(entry).is_absolute()


def _parquet_rows(paths: list[str], columns: tuple[str, ...]) -> Iterator[dict]:
    """Yield the rows of the parquet files, reading on this thread only."""
    for path in paths:
        with fsspec.open(path, "rb") as file:
            parquet = pq.ParquetFile(file, pre_buffer=False)
            for batch in parquet.iter_batches(_BATCH_ROWS, columns=list(columns), use_threads=False):
                yield from batch.to_pylist()


def _open_stream(src: Source, config: str | None, columns: tuple[str, ...]) -> tuple[IterableDataset, str | None, list]:
    """Return the stream, the repo commit it is pinned to (None if nothing comes from the repo) and its files."""
    split, data_files = src.sample["split"], src.sample.get("data_files")
    entries = [data_files] if isinstance(data_files, str) else list(data_files or [])
    revision = None
    if not entries or any(map(_in_repo, entries)):
        revision = HfApi().dataset_info(src.hf_id).sha
    root = f"hf://datasets/{src.hf_id}@{revision}/"
    if entries:
        paths = [root + entry if _in_repo(entry) else entry for entry in entries]
        builder = load_dataset_builder("parquet", data_files={split: paths})
        # manifests are committed, so a local file is recorded by name only
        files = [Path(e).name if Path(e).is_absolute() else e for e in entries]
    else:
        builder = load_dataset_builder(src.hf_id, config, revision=revision)
        files = [file.removeprefix(root) for file in builder.config.data_files[split]]
    if isinstance(builder.config, ParquetConfig):
        # the file list is what .shuffle() reorders; a tuple is passed through whole
        kwargs = {"paths": list(builder.config.data_files[split]), "columns": columns}
        return IterableDataset.from_generator(_parquet_rows, gen_kwargs=kwargs), revision, files
    return builder.as_streaming_dataset(split=split), revision, files


def _documents(
    rows: Iterable[dict], src: Source, lang: str | None, max_chars: int, max_docs: int | None
) -> Iterator[dict]:
    """Yield NFC documents, skipping empty ones, until the next one would pass ``max_chars`` or ``max_docs`` is met."""
    chars = count = 0
    for row in rows:
        raw = row[src.sample["text_field"]]
        text = "" if raw is None else unicodedata.normalize("NFC", raw)
        if not text.strip():
            continue
        chars += len(text)
        if chars > max_chars:
            return
        doc_id = hashlib.sha256(f"{src.id}\x00{text}".encode()).hexdigest()[:16]
        yield {"doc_id": doc_id, "text": text, "source_id": src.id, "lang": lang}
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


def sample_source(
    src: Source,
    out_dir: Path,
    *,
    lang: str | None = None,
    max_chars: int = 200_000_000,
    seed: int = 1234,
    max_docs: int | None = None,
) -> Path:
    """Sample one source into ``out_dir`` and return the parquet path.

    With ``lang``, the source's ``lang_configs`` picks the config; without ``lang_configs``, its ``lang_field`` filters
    the rows; with neither, the config is used as it is and ``lang`` is only recorded.
    """
    if src.sample is None or not src.hf_id:
        raise ValueError(f"{src.id}: needs a sample mapping and an hf_id")
    config, lang_field = src.sample["config"], None
    if lang is not None:
        lang_configs = src.sample.get("lang_configs")
        if lang_configs is None:
            lang_field = src.sample.get("lang_field")
        elif lang in lang_configs:
            config = lang_configs[lang]
        else:
            raise ValueError(f"{src.id}: no config for lang {lang!r} in lang_configs")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.id if lang is None else f"{src.id}.{lang}"
    parquet, manifest = out_dir / f"{stem}.parquet", out_dir / f"{stem}.manifest.json"
    parquet_tmp, manifest_tmp = out_dir / f"{parquet.name}.tmp", out_dir / f"{manifest.name}.tmp"
    try:
        try:
            columns = (src.sample["text_field"], *([lang_field] if lang_field else []))
            stream, revision, files = _open_stream(src, config, columns)
            if lang_field:
                stream = stream.filter(lambda row: row[lang_field] == lang)
            stream = stream.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)
            rows, chars = _write(parquet_tmp, _documents(stream, src, lang, max_chars, max_docs))
        except Exception as error:
            raise RuntimeError(f"{src.id}: sampling {src.hf_id} failed: {error!r}") from error
        if not rows:
            raise RuntimeError(f"{src.id}: no documents sampled from {src.hf_id} (config {config!r}, lang {lang!r})")
        with parquet_tmp.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        record = {
            "source_id": src.id,
            "hf_id": src.hf_id,
            "revision": revision,
            "files": files,
            "rows": rows,
            "chars": chars,
            "sha256": digest,
            "seed": seed,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        manifest_tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        parquet.unlink(missing_ok=True)
        os.replace(manifest_tmp, manifest)
        os.replace(parquet_tmp, parquet)
    finally:
        parquet_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
    return parquet


def read_sample(path: Path) -> pa.Table:
    return pq.read_table(path)

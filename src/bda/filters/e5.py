"""E5, does English-tuned cleaning erase India? Matched slices, retention, calibration and the frozen rules (issue #6).

``python -m bda.filters.e5 draw --config experiments/E5/slices.yaml --out data/E5 [--smoke]``
``python -m bda.filters.e5 score --config experiments/E5/slices.yaml --slices data/E5/slices --out data/E5/results``
``python -m bda.filters.e5 tables --results data/E5/results`` (the aggregate files again, from the saved scores)

**Slices** are read from parquet column by column: the files are put in an order set by the seed, rows are taken in turn
from up to ``interleave`` of them, and they pass through a shuffle buffer. It is deterministic, not uniform over the
split: a sample much smaller than the split comes from the starts of a few files. Texts are NFC, as in our pipeline.

**Variants.** Each heuristic is scored three ways, so that the tokenizer and the script rules can be told apart:
``english-original`` is datatrove itself, ``english-ours`` our re-implementation with the English profile (whitespace
words instead of spaCy's), ``script-aware`` our re-implementation with the document's own profile. C4 runs under both of
its presets, ``c4_default`` and ``c4_fineweb``. The classifier has two variants: ``english-original`` keeps
``int_score >= 3``; ``script-aware`` uses a per-language score threshold calibrated on Pralekha half A, and is missing
where there is no calibration (Assamese).

**Routing** (script-aware). A document whose dominant script is Latin gets the English profile; any other gets the profile
of its slice's language, which is assumed known. Romanized Hindi therefore gets the English profile. No IndicLID.

**Decidability.** A rule is applied only where its reference retention can carry it: ``material_bias`` needs a
reference of 15% or more (else no slice could be 15 points below it), ``recipe_acceptable`` one above 5% (else 0 would
pass). Other rows say "not decidable". **Calibration** (R-M3-5) needs 200 half-A pairs and 20 English passes; a
language with fewer is "uncalibrated" and has no script-aware classifier row.

**Source filtering.** FineWeb and FineWeb-2 documents already passed their own pipelines' filters ("pre-filtered");
PIB, parliament and Hinglish text is "raw". Retention on the two kinds is not comparable without saying so.

**Not covered** by E5: IndicLID, Tanglish and Banglish, and E15's classifier. Issue #6 is not closed by this run alone.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
import unicodedata
import warnings
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfFileSystem

from bda.audit.script import script_profile, script_purity
from bda.audit.text import normalise
from bda.filters.edu import EDU_ID, EDU_REVISION, KEEP_INT_SCORE, int_score
from bda.filters.heuristics import (
    ENGLISH,
    c4_quality,
    derive_stop_words,
    gopher_quality,
    gopher_repetition,
    script_aware,
)

LANG_SCRIPT = {
    "hi": "Devanagari",
    "bn": "Bengali",
    "mr": "Devanagari",
    "te": "Telugu",
    "ta": "Tamil",
    "gu": "Gujarati",
    "ur": "Arabic",
    "kn": "Kannada",
    "or": "Oriya",
    "ml": "Malayalam",
    "pa": "Gurmukhi",
    "as": "Bengali",
}
SLICE_SCHEMA = pa.schema(
    [(name, pa.string()) for name in ("doc_id", "text", "slice", "lang", "register", "pair_id", "half")]
)
VARIANTS = ("english-original", "english-ours", "script-aware")
C4_PRESETS = {"c4_default": "c4-default", "c4_fineweb": "fineweb"}
SPARE = ("en_global", "en_indian")  # the FineWeb slices that keep spare documents for Task 7
NOT_COVERED = ("IndicLID routing", "Tanglish and Banglish", "E15 classifier")
PREFILTERED = ("en_global", "en_indian", "indic_web", "stopwords")  # FineWeb and FineWeb-2 text
MATERIAL_MIN_REFERENCE = 0.15  # below this no slice can be 15 points under the reference
RECIPE_MIN_REFERENCE = 0.05  # at or below this, keeping nothing would still be within 5 points
CALIBRATION_MIN_PAIRS = 200  # R-M3-5
CALIBRATION_MIN_PASSES = 20
_ROWS = 1_000  # rows read from parquet at a time


# ----------------------------------------------------------------------------------------------------------- the rules


def india_host(url: str | None) -> bool:
    """Whether the URL's host is ``in`` or ends in ``.in`` (co.in, gov.in, nic.in, ac.in, org.in, ...)."""
    try:
        host = urlsplit(url or "").hostname
    except ValueError:
        return False
    host = (host or "").rstrip(".")
    return host == "in" or host.endswith(".in")


def pair_id(src_text: str) -> str:
    return hashlib.sha256(normalise(src_text).encode()).hexdigest()[:16]


def half_of(pair: str) -> str:
    return "A" if int(pair, 16) % 2 == 0 else "B"


def material_bias(ret: float, ret_global_en: float, points: float = 15.0) -> bool:
    """Issue #6's frozen rule: retention ``points`` or more below global English, at the same threshold."""
    return ret_global_en - ret >= points / 100 - 1e-9


def recipe_acceptable(ret: float, ret_en_matched: float, points: float = 5.0) -> bool:
    """The spec's E5 rule: within ``points`` of the English reference, at matched quality."""
    return abs(ret - ret_en_matched) <= points / 100 + 1e-9


def calibrate_thresholds(en_retention_a: float, xx_scores_a: dict[str, np.ndarray]) -> dict[str, float]:
    """Per language, the score among its own half-A scores whose half-A retention (score >= it) is closest to English's.

    A tie goes to the higher, stricter threshold.
    """
    thresholds = {}
    for lang, scores in xx_scores_a.items():
        ordered = np.sort(np.asarray(scores))
        if not len(ordered):
            raise ValueError(f"{lang}: no half-A scores to calibrate on")
        candidates = np.unique(ordered)
        retention = (len(ordered) - np.searchsorted(ordered, candidates, side="left")) / len(ordered)
        distance = np.abs(retention - en_retention_a)
        thresholds[lang] = float(candidates[distance <= distance.min() + 1e-12].max())
    return thresholds


def source_filtering(slice_name: str) -> str:
    """ "pre-filtered" for text that already passed FineWeb's or FineWeb-2's own filters, else "raw"."""
    group = slice_name.removesuffix("_spare").split(".")[0]
    return "pre-filtered" if group in PREFILTERED else "raw"


def _per_language(filter_name: str, variant: str, lang: str) -> bool:
    """Whether a row's classifier threshold is its language's own; English and romanized rows keep the default."""
    return (filter_name, variant) == ("edu", "script-aware") and lang in LANG_SCRIPT


def column_label(filter_name: str, variant: str, lang: str) -> str:
    """What the retention of ``lang`` under (filter, variant) was measured with."""
    if filter_name == "edu":
        if _per_language(filter_name, variant, lang):
            return "per-language thresholds"
        return f"FineWeb-Edu int_score>={KEEP_INT_SCORE}"
    if variant == "english-original":
        return "datatrove 0.11.0, FineWeb C4 arguments" if filter_name == "c4_fineweb" else "datatrove 0.11.0 defaults"
    return "ours, English profile" if variant == "english-ours" else "ours, script-aware profile"


# -------------------------------------------------------------------------------------------------------------- slices


def _files(block: dict, split: str = "") -> tuple[list[str], str]:
    """The parquet files of one split, and the prefix to cut from them to name them inside the repo."""
    pattern = block["files"].format(split=split)
    if "root" in block:  # a local copy of the repo (tests)
        prefix = f"{block['root']}/"
        files = [str(path) for path in Path(block["root"]).glob(pattern)]
    else:
        prefix = f"hf://datasets/{block['hf_id']}@{block['revision']}/"
        files = [f"hf://{path}" for path in HfFileSystem().glob(prefix.removeprefix("hf://") + pattern)]
    if not files:
        raise FileNotFoundError(f"no files match {pattern!r} in {block['hf_id']}@{block['revision']}")
    return sorted(files), prefix


def _file_rows(path: str, columns: list[str], stats: Counter) -> Iterator[dict]:
    """The rows of one parquet file, without pyarrow's background threads (see ``bda.fetch.sample``)."""
    with fsspec.open(path, "rb") as file:
        parquet = pq.ParquetFile(file, pre_buffer=False, buffer_size=1 << 20)
        for group in range(parquet.metadata.num_row_groups):
            chunks = parquet.metadata.row_group(group)
            stats["bytes_read"] += sum(
                chunks.column(i).total_compressed_size
                for i in range(chunks.num_columns)
                if chunks.column(i).path_in_schema in columns
            )
            for batch in parquet.iter_batches(_ROWS, row_groups=[group], columns=columns, use_threads=False):
                yield from batch.to_pylist()


def _stream(
    files: list[str],
    columns: list[str],
    stats: Counter,
    *,
    seed: int,
    buffer: int,
    interleave: int = 4,
    max_rows: float = math.inf,
    max_bytes: float = math.inf,
) -> Iterator[dict]:
    """Rows in a seeded order. ``stats`` counts ``rows_scanned`` and ``bytes_read`` (the compressed column chunks of the
    row groups opened); reading stops at ``max_rows`` or ``max_bytes`` and what the buffer holds is still given out."""
    rng = random.Random(seed)
    waiting = list(files)
    rng.shuffle(waiting)

    def rows() -> Iterator[dict]:
        active = []
        while waiting or active:
            while waiting and len(active) < interleave:
                active.append(_file_rows(waiting.pop(0), columns, stats))
            for reader in list(active):
                if stats["rows_scanned"] >= max_rows or stats["bytes_read"] >= max_bytes:
                    return
                row = next(reader, None)
                if row is None:
                    active.remove(reader)
                    continue
                stats["rows_scanned"] += 1
                yield row

    held = []
    for row in rows():
        if len(held) < buffer:
            held.append(row)
            continue
        i = rng.randrange(buffer)
        yield held[i]
        held[i] = row
    rng.shuffle(held)
    yield from held


def _nfc(value: str | None) -> str:
    """NFC and nothing else, as in our pipeline. ``bda.audit.text.normalise`` also lower-cases, which would change what
    the case-sensitive stop-word rule sees."""
    return unicodedata.normalize("NFC", value or "")


def _text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def _dominant_script(text: str) -> str | None:
    return next(iter(script_profile(text)), None)


def _document(source_id: str, text: str, name: str, lang: str, register: str, pair: str | None = None) -> dict:
    return {
        "doc_id": hashlib.sha256(f"{source_id}\x00{text}".encode()).hexdigest()[:16],
        "text": text,
        "slice": name,
        "lang": lang,
        "register": register,
        "pair_id": pair,
        "half": half_of(pair) if pair else None,
    }


def _write_slice(out: Path, name: str, documents: list[dict], record: dict) -> Path:
    """Write the parquet and its manifest through ``*.tmp``; a parquet never exists without its manifest."""
    parquet, manifest = out / f"{name}.parquet", out / "manifests" / f"{name}.json"
    parquet_tmp, manifest_tmp = parquet.with_name(f"{parquet.name}.tmp"), manifest.with_name(f"{manifest.name}.tmp")
    try:
        pq.write_table(pa.Table.from_pylist(documents, schema=SLICE_SCHEMA), parquet_tmp)
        record = {
            "slice": name,
            "source_filtering": source_filtering(name),
            **record,
            "rows": len(documents),
            "chars": sum(len(document["text"]) for document in documents),
            "sha256": hashlib.sha256(parquet_tmp.read_bytes()).hexdigest(),
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        manifest_tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        parquet.unlink(missing_ok=True)
        os.replace(manifest_tmp, manifest)
        os.replace(parquet_tmp, parquet)
    finally:
        parquet_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
    scanned = (
        f", {record['rows_scanned']:,} rows scanned, {record['bytes_read'] / 1e6:,.0f} MB"
        if "rows_scanned" in record
        else ""
    )
    print(f"{name}: {len(documents):,} documents{scanned}", flush=True)
    return parquet


def _source(block: dict, files: list[str], prefix: str) -> dict:
    return {"hf_id": block["hf_id"], "revision": block["revision"], "files": [f.removeprefix(prefix) for f in files]}


def _settings(cfg: dict, block: dict, **counts) -> dict:
    """What a manifest must say for its slice to be kept by a later ``draw``."""
    base = {"revision": block["revision"], "seed": cfg["seed"], "buffer": block["buffer"]}
    return base | {"interleave": block.get("interleave", 4), **counts}


def _drawn(out: Path, expected: dict[str, dict]) -> dict[str, Path] | None:
    """The paths of a group of slices if every parquet and manifest is there and matches ``expected``, else None."""
    paths = {}
    for name, settings in expected.items():
        parquet, manifest = out / f"{name}.parquet", out / "manifests" / f"{name}.json"
        if not (parquet.exists() and manifest.exists()):
            return None
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if any(record.get(key) != value for key, value in settings.items()):
            return None
        paths[name] = parquet
    print(f"{', '.join(paths)}: already drawn, kept", flush=True)
    return paths


def _draw_pralekha(cfg: dict, out: Path) -> dict[str, Path]:
    block, paths = cfg["pralekha"], {}
    for lang, split in block["splits"].items():
        settings = _settings(cfg, block, wanted=block["pairs_per_language"])
        if done := _drawn(out, {f"pralekha.{lang}": settings, f"pralekha.en.{lang}": settings}):
            paths |= done
            continue
        files, prefix = _files(block, split)
        stats, skipped, pairs = Counter(), Counter(), {}
        columns = ["src_txt", "tgt_txt"]
        rows = _stream(
            files, columns, stats, seed=cfg["seed"], buffer=block["buffer"], interleave=block.get("interleave", 4)
        )
        for row in rows:
            src, tgt = _nfc(row["src_txt"]), _nfc(row["tgt_txt"])
            if not src.strip() or not tgt.strip():
                skipped["empty"] += 1
            elif src == tgt or _dominant_script(tgt) != LANG_SCRIPT[lang]:
                skipped["not_translated"] += 1
            elif _dominant_script(src) != "Latin":
                skipped["source_not_latin"] += 1
            elif pair_id(src) in pairs:
                skipped["duplicate_source"] += 1
            else:
                pairs[pair_id(src)] = (src, tgt)
                if len(pairs) == block["pairs_per_language"]:
                    break
        record = {
            **_source(block, files, prefix),
            **settings,
            **stats,
            "skipped": dict(skipped),
            "short_by": block["pairs_per_language"] - len(pairs),
        }
        for name, side, side_lang in ((f"pralekha.{lang}", 1, lang), (f"pralekha.en.{lang}", 0, "en")):
            documents = [
                _document("pralekha", sides[side], name, side_lang, "government", pair) for pair, sides in pairs.items()
            ]
            paths[name] = _write_slice(out, name, documents, record)
    return paths


def _local_sample(path: str) -> tuple[list[dict], dict]:
    """A parquet sample on disk (E1's) and what may be recorded about it: names and hashes, never paths."""
    path = Path(path)
    rows = pq.read_table(path, columns=["doc_id", "text"]).to_pylist()
    record = {"sample": path.name, "sample_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = path.with_suffix(".manifest.json")
    if manifest.exists():
        source = json.loads(manifest.read_text(encoding="utf-8"))
        record |= {key: source[key] for key in ("hf_id", "revision", "config", "split") if key in source}
    return rows, record


def _draw_indic_web(cfg: dict, out: Path) -> dict[str, Path]:
    block, paths = cfg["indic_web"], {}
    wanted, wanted_stop = block["docs_per_language"], block["stopword_docs_per_language"]
    for lang, split in block["splits"].items():
        fallback = block.get("stopword_files", {}).get(lang)
        settings = _settings(cfg, block, wanted=wanted)
        if fallback:
            sample_sha256 = hashlib.sha256(Path(fallback).read_bytes()).hexdigest()
            stop_settings = {"seed": cfg["seed"], "wanted": wanted_stop, "sample_sha256": sample_sha256}
        else:
            stop_settings = _settings(cfg, block, wanted=wanted_stop, after=wanted)
        if done := _drawn(out, {f"indic_web.{lang}": settings, f"stopwords.{lang}": stop_settings}):
            paths |= done
            continue
        files, prefix = _files(block, split)
        target = wanted + (0 if fallback else wanted_stop)
        stats, seen, texts = Counter(), set(), []
        rows = _stream(files, ["text"], stats, seed=cfg["seed"], buffer=block["buffer"])
        for row in rows:
            text = _nfc(row["text"])
            if not text.strip() or (key := _text_hash(text)) in seen:
                continue
            seen.add(key)
            texts.append(text)
            if len(texts) == target:
                break
        source = {**_source(block, files, prefix), **stats}
        web, stop = texts[:wanted], texts[wanted:]
        stop_record = source | stop_settings | {"split_of_stop_words": "test, documents in no scored slice"}
        if fallback:
            sample, sample_record = _local_sample(fallback)
            web_hashes = {_text_hash(text) for text in web}
            candidates = [
                t for t in (_nfc(row["text"]) for row in sample) if t.strip() and _text_hash(t) not in web_hashes
            ]
            stop = random.Random(cfg["seed"]).sample(candidates, min(wanted_stop, len(candidates)))
            stop_record = {
                **sample_record,
                **stop_settings,
                "split_of_stop_words": "E1 sample, documents in no scored slice",
            }
        for name, documents, note, short in (
            (f"indic_web.{lang}", web, source | settings, wanted - len(web)),
            (f"stopwords.{lang}", stop, stop_record, wanted_stop - len(stop)),
        ):
            paths[name] = _write_slice(
                out,
                name,
                [_document("fineweb-2", text, name, lang, "web") for text in documents],
                note | {"short_by": short},
            )
    return paths


def _draw_english(cfg: dict, out: Path) -> dict[str, Path]:
    block = cfg["english"]
    wanted, own = block["docs_per_slice"], block["e5_docs"]
    settings = _settings(
        cfg, block, wanted=wanted, e5_docs=own, max_rows=block["max_rows"], max_bytes=block["max_bytes"]
    )
    names = [*SPARE, *(f"{name}_spare" for name in SPARE)]
    if (out / "manifests" / "spare_ids.json").exists() and (done := _drawn(out, dict.fromkeys(names, settings))):
        return done
    # written last: a redraw that dies half way must not leave the ids of the spares it replaces
    (out / "manifests" / "spare_ids.json").unlink(missing_ok=True)
    files, prefix = _files(block)
    stats, seen, taken = Counter(), set(), {name: [] for name in SPARE}
    rows = _stream(
        files,
        ["text", "url"],
        stats,
        seed=cfg["seed"],
        buffer=block["buffer"],
        interleave=block.get("interleave", 4),
        max_rows=block["max_rows"],
        max_bytes=block["max_bytes"],
    )
    for row in rows:
        name = "en_indian" if india_host(row["url"]) else "en_global"
        if len(taken[name]) < wanted:
            text = _nfc(row["text"])
            if text.strip() and (key := _text_hash(text)) not in seen:
                seen.add(key)
                taken[name].append(text)
        if all(len(texts) == wanted for texts in taken.values()):
            break
    definitions = {
        "en_global": "FineWeb pages whose URL host is not `in` and does not end in `.in`",
        "en_indian": "FineWeb pages whose URL host is `in` or ends in `.in`: served from Indian domains, "
        "not proof of Indian authorship",
    }
    paths, spare_ids = {}, {}
    for name, texts in taken.items():
        record = {
            **_source(block, files, prefix),
            "definition": definitions[name],
            **settings,
            **stats,  # one scan fills both slices
            "short_by": wanted - len(texts),
        }
        documents = [_document("fineweb", text, name, "en", "web") for text in texts]
        spare = [document | {"slice": f"{name}_spare"} for document in documents[own:]]
        paths[name] = _write_slice(out, name, documents[:own], record)
        paths[f"{name}_spare"] = _write_slice(out, f"{name}_spare", spare, record)
        spare_ids[name] = [document["doc_id"] for document in spare]
    record = {"seed": cfg["seed"], "hf_id": block["hf_id"], "revision": block["revision"], **spare_ids}
    tmp = out / "manifests" / "spare_ids.json.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, tmp.with_suffix(""))
    return paths


def _draw_local(cfg: dict, out: Path) -> dict[str, Path]:
    paths = {}
    for name, lang, register in (("en_parliament", "en", "parliament"), ("hinglish", "hi-Latn", "conversational")):
        block = cfg[name]
        rows, record = _local_sample(block["sample"])
        texts = {row["doc_id"]: _nfc(row["text"]) for row in rows}
        eligible = [doc_id for doc_id, text in texts.items() if text.strip()]
        if "min_latin" in block:
            eligible = [i for i in eligible if script_purity(texts[i], "Latin") >= block["min_latin"]]
            record["min_latin"] = block["min_latin"]
        chosen = random.Random(cfg["seed"]).sample(eligible, min(block["docs"], len(eligible)))
        documents = [_document("", texts[i], name, lang, register) | {"doc_id": i} for i in chosen]
        record |= {"seed": cfg["seed"], "eligible": len(eligible), "short_by": block["docs"] - len(chosen)}
        paths[name] = _write_slice(out, name, documents, record)
    return paths


def _check_disjoint(paths: dict[str, Path]) -> None:
    """Spare FineWeb documents are in no scored slice; stop words come from no document that is scored."""
    hashes = {
        name: {_text_hash(text) for text in pq.read_table(path, columns=["text"]).column("text").to_pylist()}
        for name, path in paths.items()
    }
    pairs = [(f"{a}_spare", b) for a in SPARE for b in paths if b != f"{a}_spare"]
    pairs += [("en_global", "en_indian")]
    pairs += [(name, name.replace("stopwords.", "indic_web.")) for name in paths if name.startswith("stopwords.")]
    for a, b in pairs:
        if a in hashes and b in hashes and hashes[a] & hashes[b]:
            raise RuntimeError(f"{a} and {b} share {len(hashes[a] & hashes[b])} documents")


def draw_slices(cfg: dict, out: Path) -> dict[str, Path]:
    """Write ``<out>/<slice>.parquet`` and ``<out>/manifests/<slice>.json`` for every slice of ``cfg``; return the paths.

    ``<out>/manifests/spare_ids.json`` lists the FineWeb documents held back for Task 7 (they are in ``*_spare``).
    """
    out = Path(out)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    paths = {
        **_draw_pralekha(cfg, out),
        **_draw_indic_web(cfg, out),
        **_draw_english(cfg, out),
        **_draw_local(cfg, out),
    }
    _check_disjoint(paths)
    return paths


# -------------------------------------------------------------------------------------------------------------- scores


def route(text: str, lang: str) -> str:
    """The language whose script-aware profile a document of a ``lang`` slice gets: see the module's note."""
    return "en" if lang not in LANG_SCRIPT or _dominant_script(text) == "Latin" else lang


def stop_word_lists(docs: pd.DataFrame) -> dict[str, dict]:
    """The stop words of each language and where they came from; ``docs`` may hold only ``stopwords.<lang>`` slices."""
    lists = {
        "en": {
            "words": sorted(ENGLISH.stop_words),
            "source": "the English list of datatrove 0.11.0 (gopher_quality_filter.py:10), derived from no slice",
            "docs": None,
        }
    }
    for name, group in docs.groupby("slice"):
        kind, _, lang = name.partition(".")
        if kind != "stopwords":
            raise ValueError(f"stop words come only from stopwords.<lang> slices, not {name}")
        lists[lang] = {
            "words": derive_stop_words(group["text"]),
            "source": f"the 8 most frequent words of {name}: FineWeb-2 documents in no scored slice (see its manifest)",
            "docs": len(group),
        }
    return lists


def heuristic_rows(docs: pd.DataFrame, stop_words: dict[str, list[str]]) -> pd.DataFrame:
    """One row per document, heuristic filter and variant: kept, the characters kept, and the first failing rule."""
    from bda.filters.datatrove_ref import datatrove_verdicts  # the ``filters`` extra

    texts = list(docs["text"])
    original = datatrove_verdicts(texts)
    fineweb = datatrove_verdicts(texts, c4_config="fineweb", filters=("c4_quality",))
    profiles = {}
    columns = {key: [] for key in ("doc_id", "slice", "lang", "register", "half", "filter", "variant", "threshold")}
    columns |= {"kept": [], "chars": [], "chars_kept": [], "failed": []}
    for doc, theirs, theirs_fineweb in zip(docs.itertuples(index=False), original, fineweb, strict=True):
        routed = route(doc.text, doc.lang)
        if routed not in profiles:
            words = ENGLISH.stop_words if routed == "en" and "en" not in stop_words else stop_words[routed]
            profiles[routed] = script_aware(routed, words)
        aware = profiles[routed]
        verdicts = {
            "gopher_quality": (theirs["gopher_quality"], gopher_quality(doc.text), gopher_quality(doc.text, aware)),
            "gopher_repetition": (
                theirs["gopher_repetition"],
                gopher_repetition(doc.text),
                gopher_repetition(doc.text, aware),
            ),
        }
        for name, preset in C4_PRESETS.items():
            reference = theirs if preset == "c4-default" else theirs_fineweb
            verdicts[name] = (
                reference["c4_quality"],
                c4_quality(doc.text, ENGLISH, preset),
                c4_quality(doc.text, aware, preset),
            )
        for name, by_variant in verdicts.items():
            for variant, verdict in zip(VARIANTS, by_variant, strict=True):
                kept_text = doc.text if verdict.kept_text is None else verdict.kept_text
                row = (
                    doc.doc_id,
                    doc.slice,
                    doc.lang,
                    doc.register,
                    doc.half,
                    name,
                    variant,
                    C4_PRESETS.get(name, "datatrove-defaults"),
                    verdict.keep,
                    len(doc.text),
                    len(kept_text) if verdict.keep else 0,
                    verdict.failed[0] if verdict.failed else None,
                )
                for column, value in zip(columns.values(), row, strict=True):
                    column.append(value)
    return pd.DataFrame(columns)


def edu_rows(docs: pd.DataFrame, scores: np.ndarray, thresholds: dict[str, float]) -> pd.DataFrame:
    """One row per document and classifier variant; ``scores`` are aligned with ``docs``."""
    default = f"int_score>={KEEP_INT_SCORE}"
    rows = []
    for doc, score in zip(docs.itertuples(index=False), scores, strict=True):
        english = int_score(score) >= KEEP_INT_SCORE
        variants = [("english-original", default, english)]
        if doc.lang not in LANG_SCRIPT:  # English and romanized text keep the published rule
            variants.append(("script-aware", default, english))
        elif doc.lang in thresholds:
            threshold = thresholds[doc.lang]
            variants.append(("script-aware", f"score>={threshold:.4f}", bool(score >= threshold)))
        for variant, threshold, kept in variants:
            rows.append(
                (
                    doc.doc_id,
                    doc.slice,
                    doc.lang,
                    doc.register,
                    doc.half,
                    "edu",
                    variant,
                    threshold,
                    kept,
                    len(doc.text),
                    len(doc.text) if kept else 0,
                    None if kept else "below_threshold",
                )
            )
    columns = ["doc_id", "slice", "lang", "register", "half", "filter", "variant", "threshold", "kept", "chars"]
    return pd.DataFrame(rows, columns=[*columns, "chars_kept", "failed"])


def calibrate(docs: pd.DataFrame, scores: np.ndarray) -> dict[str, dict]:
    """Per language, on Pralekha half A: the threshold that gives the Indic side the retention the English side of the
    same documents has under ``int_score >= 3``.

    With fewer than 200 pairs or 20 English passes the language is ``uncalibrated`` and has no threshold (R-M3-5).
    ``n`` is the number of half-A pairs, ``en_passes`` the English sides that pass.
    """
    half_a = docs["half"] == "A"
    result = {}
    for lang in LANG_SCRIPT:
        english = scores[(half_a & (docs["slice"] == f"pralekha.en.{lang}")).to_numpy()]
        other = scores[(half_a & (docs["slice"] == f"pralekha.{lang}")).to_numpy()]
        if not len(english) or not len(other):
            continue
        passes = sum(int_score(score) >= KEEP_INT_SCORE for score in english)
        entry = {"status": "uncalibrated", "n": len(other), "en_passes": passes, "threshold": None}
        if len(other) >= CALIBRATION_MIN_PAIRS and passes >= CALIBRATION_MIN_PASSES:
            retention = passes / len(english)
            entry |= {"status": "calibrated", "threshold": calibrate_thresholds(retention, {lang: other})[lang]}
            entry["en_retention_half_a"] = retention
        result[lang] = entry
    return result


def _wilson(kept: np.ndarray, n: np.ndarray, z: float = 1.959963984540054) -> tuple[np.ndarray, np.ndarray]:
    """The Wilson score interval, 95%."""
    share = kept / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def retention_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Retention in documents and in characters for every slice, filter and variant, with a Wilson 95% interval."""
    keys = ["slice", "lang", "register", "filter", "variant", "threshold"]
    table = (
        scores.groupby(keys, sort=False)
        .agg(n_docs=("kept", "size"), kept=("kept", "sum"), chars=("chars", "sum"), chars_kept=("chars_kept", "sum"))
        .reset_index()
    )
    table["kept"] = table["kept"].astype(int)
    table["retention"] = table["kept"] / table["n_docs"]
    table["chars_retention"] = table.pop("chars_kept") / table.pop("chars")
    table["ci_low"], table["ci_high"] = _wilson(table["kept"].to_numpy(), table["n_docs"].to_numpy())
    table["label"] = [
        column_label(f, v, lang) for f, v, lang in zip(table["filter"], table["variant"], table["lang"], strict=True)
    ]
    table["source_filtering"] = [source_filtering(name) for name in table["slice"]]
    return table


def decide(table: pd.DataFrame, half_b: pd.DataFrame) -> list[dict]:
    """Apply the two frozen rules. ``table`` is the retention of every slice, ``half_b`` that of Pralekha half B.

    - ``material_bias``: every slice against ``en_global``, same filter and variant.
    - ``recipe_acceptable`` (5 points, at matched quality): Indian English (``en_indian``, ``en_parliament``, PIB English
      pooled over languages) against ``en_global``; each Pralekha language against the English of the same documents on
      half B. As an extra comparison, ``en_indian`` and ``en_parliament`` against PIB English.

    ``result`` is True or False only where ``decidable``; else it is "not decidable" (see the module's note).
    ``confounded`` marks a comparison of pre-filtered text with raw text.
    ``threshold_basis`` is "per-language thresholds" for the script-aware classifier on an Indic language, "same
    threshold" otherwise (its English and romanized rows keep the default).
    """
    rows = []

    def add(rule, key, slice_name, lang, measured, reference_name, reference):
        (retention, n_docs), (reference_retention, reference_n) = measured, reference
        if rule == "material_bias":
            check, decidable = material_bias, reference_retention >= MATERIAL_MIN_REFERENCE - 1e-9
        else:
            check, decidable = recipe_acceptable, reference_retention > RECIPE_MIN_REFERENCE + 1e-9
        rows.append(
            {
                "rule": rule,
                "filter": key[0],
                "variant": key[1],
                "label": column_label(*key, lang),
                "slice": slice_name,
                "lang": lang,
                "source_filtering": source_filtering(slice_name),
                "n_docs": int(n_docs),
                "retention": round(float(retention), 6),
                "reference": reference_name,
                "reference_source_filtering": source_filtering(reference_name),
                "confounded": source_filtering(slice_name) != source_filtering(reference_name),
                "reference_n": int(reference_n),
                "reference_retention": round(float(reference_retention), 6),
                "ratio": round(float(retention / reference_retention), 6) if reference_retention else None,
                "threshold_basis": "per-language thresholds" if _per_language(*key, lang) else "same threshold",
                "decidable": bool(decidable),
                "result": bool(check(retention, reference_retention)) if decidable else "not decidable",
            }
        )

    for key, group in table.groupby(["filter", "variant"], sort=False):
        by_slice = {row.slice: (row.retention, row.n_docs) for row in group.itertuples()}
        if "en_global" not in by_slice:
            continue
        reference = by_slice["en_global"]
        for row in group[group["slice"] != "en_global"].itertuples():
            add("material_bias", key, row.slice, row.lang, by_slice[row.slice], "en_global", reference)
        parts = group[group["slice"].str.startswith("pralekha.en.")]
        pib = (parts["kept"].sum() / parts["n_docs"].sum(), parts["n_docs"].sum()) if len(parts) else None
        for row in group[group["slice"].isin(["en_indian", "en_parliament"])].itertuples():
            add("recipe_acceptable", key, row.slice, row.lang, by_slice[row.slice], "en_global", reference)
            if pib:
                add("recipe_acceptable", key, row.slice, row.lang, by_slice[row.slice], "pralekha.en", pib)
        if pib:
            add("recipe_acceptable", key, "pralekha.en", "en", pib, "en_global", reference)
    for key, group in half_b.groupby(["filter", "variant"], sort=False):
        by_slice = {row.slice: (row.retention, row.n_docs) for row in group.itertuples()}
        for row in group[group["lang"] != "en"].itertuples():
            english = f"pralekha.en.{row.lang}"
            if english in by_slice:
                add(
                    "recipe_acceptable",
                    key,
                    row.slice,
                    row.lang,
                    by_slice[row.slice],
                    f"{english} (half B)",
                    by_slice[english],
                )
    return rows


def failed_rules(scores: pd.DataFrame) -> pd.DataFrame:
    """The first failing rule of the dropped documents: per slice, filter and variant, how many and what share of the
    slice's documents. Most frequent first."""
    keys = ["slice", "lang", "filter", "variant"]
    n_docs = scores.groupby(keys, sort=False).size().rename("n_docs")
    dropped = scores[~scores["kept"].astype(bool)].groupby([*keys, "failed"], sort=False).size().rename("n_failed")
    table = dropped.reset_index().join(n_docs, on=keys)
    table["share_of_docs"] = table["n_failed"] / table["n_docs"]
    table["source_filtering"] = [source_filtering(name) for name in table["slice"]]
    return table.sort_values([*keys, "n_failed"], ascending=[True, True, True, True, False], ignore_index=True)


def summary_line(rows: list[dict]) -> str:
    """Material-bias rows before and after the script-aware fix, over the (filter, slice) pairs that can be decided both
    ways: a pair with no script-aware row (an uncalibrated language) counts on neither side."""
    results = {
        (row["filter"], row["slice"], row["variant"]): row["result"]
        for row in rows
        if row["rule"] == "material_bias" and row["result"] != "not decidable"
    }
    pairs = {(f, name) for f, name, variant in results if variant == "script-aware"}
    pairs &= {(f, name) for f, name, variant in results if variant == "english-original"}
    before, after = (sum(results[*pair, variant] for pair in pairs) for variant in ("english-original", "script-aware"))
    return (
        f"material bias, over the {len(pairs)} (filter, slice) pairs decidable both ways: "
        f"{before} before the script-aware fix, {after} after"
    )


# ---------------------------------------------------------------------------------------------------------------- runs


def _write_json(path: Path, record: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def slice_names(cfg: dict) -> list[str]:
    """The slices that ``draw_slices`` writes for ``cfg``."""
    names = [f"pralekha.{side}{lang}" for lang in cfg["pralekha"]["splits"] for side in ("", "en.")]
    names += [f"{kind}.{lang}" for lang in cfg["indic_web"]["splits"] for kind in ("indic_web", "stopwords")]
    return [*names, *SPARE, *(f"{name}_spare" for name in SPARE), "en_parliament", "hinglish"]


def load_slices(slices: Path, cfg: dict) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """The frames and manifests of exactly the slices of ``cfg``. Other parquet files are ignored, with a warning."""
    names = slice_names(cfg)
    manifest = {name: slices / "manifests" / f"{name}.json" for name in names}
    missing = [n for n in names if not ((slices / f"{n}.parquet").exists() and manifest[n].exists())]
    if missing:
        raise FileNotFoundError(f"{slices}: slices of the config not drawn: {', '.join(missing)}")
    if stale := sorted(path.stem for path in slices.glob("*.parquet") if path.stem not in names):
        warnings.warn(f"{slices}: ignoring slices not in the config: {', '.join(stale)}", stacklevel=2)
    frames = {name: pq.read_table(slices / f"{name}.parquet").to_pandas() for name in sorted(names)}
    return frames, {name: json.loads(manifest[name].read_text(encoding="utf-8")) for name in sorted(names)}


def _output(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _code_commit() -> str:
    """The commit of the checkout this module runs from, with "-dirty" if the tree has changes."""
    git = ["git", "-C", str(Path(__file__).parent)]
    commit = _output([*git, "rev-parse", "HEAD"])
    if not commit:
        return "unknown"
    return f"{commit}-dirty" if _output([*git, "status", "--porcelain", "--untracked-files=no"]) else commit


def write_aggregates(rows: pd.DataFrame, thresholds: dict[str, dict], out: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Write the retention tables, the failed rules and ``decision.json`` from the per-document ``rows`` and the
    calibration; return the retention of every slice and the decision rows."""
    table = retention_table(rows)
    half_b = retention_table(rows[(rows["half"] == "B") & rows["slice"].str.startswith("pralekha.")])
    for name, frame in (("retention", table), ("retention_half_b", half_b), ("failed_rules", failed_rules(rows))):
        frame.assign(tag="measured").to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    decisions = decide(table, half_b)
    _write_json(
        out / "decision.json",
        {
            "tag": "measured",
            "rules": {
                "material_bias": "retention 15 points or more below en_global, same filter and variant (issue #6); "
                "decidable only if en_global retention is at least 15%",
                "recipe_acceptable": "retention within 5 points of the English reference, at matched quality "
                "(spec, E5); decidable only if the reference retention is above 5%",
                "calibration": f"{CALIBRATION_MIN_PAIRS} half-A pairs and {CALIBRATION_MIN_PASSES} English passes, "
                "else no per-language threshold",
            },
            "uncalibrated": [lang for lang, entry in thresholds.items() if entry["status"] != "calibrated"],
            "not_covered": list(NOT_COVERED),
            "rows": decisions,
        },
    )
    return table, decisions


def score(slices: Path, out: Path, cfg: dict, *, device: str = "mps", batch: int = 32) -> None:
    """Score the slices of ``draw_slices`` and write stop words, scores, thresholds, retention and decisions to ``out``.

    The heuristic results are written before the classifier runs, so a failure there does not lose them.
    """
    from bda.filters.datatrove_ref import DATATROVE_VERSION
    from bda.filters.edu import EduClassifier

    out.mkdir(parents=True, exist_ok=True)
    frames, manifests = load_slices(slices, cfg)
    stop_frames = [frame for name, frame in frames.items() if name.startswith("stopwords.")]
    docs = pd.concat(
        [f for name, f in frames.items() if not name.startswith("stopwords.") and not name.endswith("_spare")],
        ignore_index=True,
    )
    seconds, start = {}, time.perf_counter()

    def timed(stage):
        nonlocal start
        seconds[stage] = round(time.perf_counter() - start, 1)
        print(f"{stage}: {seconds[stage]:,} s", flush=True)
        start = time.perf_counter()

    stop_words = stop_word_lists(pd.concat(stop_frames, ignore_index=True))
    _write_json(out / "stopwords.json", stop_words)
    heuristics = heuristic_rows(docs, {lang: entry["words"] for lang, entry in stop_words.items()})
    heuristics.to_parquet(out / "heuristic_scores.parquet")
    retention_table(heuristics).to_csv(out / "retention_heuristics.csv", index=False, float_format="%.6f")
    timed("heuristics")

    classifier = EduClassifier(device=device, batch=batch)
    timed("load_classifier")
    scores = classifier.scores(list(docs["text"]))
    timed("classifier")
    pd.DataFrame({"doc_id": docs["doc_id"], "slice": docs["slice"], "score": scores}).to_parquet(
        out / "edu_scores.parquet"
    )
    inputs = {name: classifier.input_shares(list(group["text"])) for name, group in docs.groupby("slice")}
    _write_json(out / "edu_input.json", {"by_slice": inputs})
    timed("classifier_input_shares")

    thresholds = calibrate(docs, scores)
    _write_json(out / "thresholds.json", thresholds)
    calibrated = {lang: entry["threshold"] for lang, entry in thresholds.items() if entry["status"] == "calibrated"}
    rows = pd.concat([heuristics, edu_rows(docs, scores, calibrated)], ignore_index=True)
    rows.to_parquet(out / "scores.parquet")
    table, decisions = write_aggregates(rows, thresholds, out)
    setup = {
        "tag": "measured",
        "date": datetime.now(UTC).date().isoformat(),
        "seed": cfg["seed"],
        "code_commit": _code_commit(),
        "device": device,
        "machine": f"{platform.system()} {platform.machine()}",
        "chip": _output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine(),
        "documents": len(docs),
        "datatrove": DATATROVE_VERSION,
        "classifier": f"{EDU_ID}@{EDU_REVISION}",
        "source_filtering": {name: source_filtering(name) for name in frames},
        "data": {
            name: {k: m[k] for k in ("hf_id", "revision", "sha256", "rows") if k in m} for name, m in manifests.items()
        },
        "seconds": seconds,
    }
    _write_json(out / "setup.json", setup)
    print(summary_line(decisions))
    print(f"{len(docs):,} documents, {len(table)} retention rows -> {out}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E5: draw the slices, then score them.")
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("draw", help="stream the slices to parquet")
    draw.add_argument("--config", type=Path, required=True)
    draw.add_argument("--out", type=Path, required=True)
    draw.add_argument("--smoke", action="store_true", help="the small check of the config's `smoke` block")
    run = commands.add_parser("score", help="stop words, filters, calibration, retention, decisions")
    run.add_argument("--config", type=Path, required=True, help="only this config's slices are read")
    run.add_argument("--slices", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--device", default="mps")
    run.add_argument("--batch", type=int, default=32)
    again = commands.add_parser("tables", help="rewrite the aggregate files from scores.parquet and thresholds.json")
    again.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "tables":
        thresholds = json.loads((args.results / "thresholds.json").read_text(encoding="utf-8"))
        _, decisions = write_aggregates(pd.read_parquet(args.results / "scores.parquet"), thresholds, args.results)
        print(summary_line(decisions))
        return
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    smoke = cfg.pop("smoke", {})
    if args.command == "score":
        score(args.slices, args.out, cfg, device=args.device, batch=args.batch)
        return
    if args.smoke:
        cfg = {key: value | smoke.get(key, {}) if isinstance(value, dict) else value for key, value in cfg.items()}
    start = time.perf_counter()
    draw_slices(cfg, args.out / "slices")
    print(f"draw: {time.perf_counter() - start:,.0f} s", flush=True)


if __name__ == "__main__":
    main()

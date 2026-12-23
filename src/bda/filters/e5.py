"""E5, does English-tuned cleaning erase India? Matched slices, retention, calibration and the frozen rules (issue #6).

``python -m bda.filters.e5 draw --config experiments/E5/slices.yaml --out data/E5 [--smoke]``
``python -m bda.filters.e5 score --slices data/E5/slices --out data/E5/results [--device mps]``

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

**Not covered** by E5: IndicLID, Tanglish and Banglish, and E15's classifier. Issue #6 is not closed by this run alone.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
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
    return normalise(value or "")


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


def _draw_pralekha(cfg: dict, out: Path) -> dict[str, Path]:
    block, paths = cfg["pralekha"], {}
    for lang, split in block["splits"].items():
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
            "seed": cfg["seed"],
            "buffer": block["buffer"],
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
        files, prefix = _files(block, split)
        fallback = block.get("stopword_files", {}).get(lang)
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
        record = {**_source(block, files, prefix), "seed": cfg["seed"], "buffer": block["buffer"], **stats}
        web, stop = texts[:wanted], texts[wanted:]
        stop_record = record | {"split_of_stop_words": "test, documents in no scored slice"}
        if fallback:
            sample, sample_record = _local_sample(fallback)
            web_hashes = {_text_hash(text) for text in web}
            candidates = [
                t for t in (_nfc(row["text"]) for row in sample) if t.strip() and _text_hash(t) not in web_hashes
            ]
            stop = random.Random(cfg["seed"]).sample(candidates, min(wanted_stop, len(candidates)))
            stop_record = {
                **sample_record,
                "seed": cfg["seed"],
                "split_of_stop_words": "E1 sample, documents in no scored slice",
            }
        for name, documents, note, short in (
            (f"indic_web.{lang}", web, record, wanted - len(web)),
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
    files, prefix = _files(block)
    wanted, own = block["docs_per_slice"], block["e5_docs"]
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
            "seed": cfg["seed"],
            "buffer": block["buffer"],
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
    """One row per document, heuristic filter and variant: kept, and the characters kept."""
    from bda.filters.datatrove_ref import datatrove_verdicts  # the ``filters`` extra

    texts = list(docs["text"])
    original = datatrove_verdicts(texts)
    fineweb = datatrove_verdicts(texts, c4_config="fineweb", filters=("c4_quality",))
    profiles = {}
    columns = {key: [] for key in ("doc_id", "slice", "lang", "register", "half", "filter", "variant", "threshold")}
    columns |= {"kept": [], "chars": [], "chars_kept": []}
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
                )
            )
    columns = ["doc_id", "slice", "lang", "register", "half", "filter", "variant", "threshold", "kept", "chars"]
    return pd.DataFrame(rows, columns=[*columns, "chars_kept"])


def calibrate(docs: pd.DataFrame, scores: np.ndarray) -> dict[str, dict]:
    """Per language, on Pralekha half A: the threshold that gives the Indic side the retention the English side of the
    same documents has under ``int_score >= 3``."""
    half_a = docs["half"] == "A"
    result = {}
    for lang in LANG_SCRIPT:
        english = scores[(half_a & (docs["slice"] == f"pralekha.en.{lang}")).to_numpy()]
        other = scores[(half_a & (docs["slice"] == f"pralekha.{lang}")).to_numpy()]
        if not len(english) or not len(other):
            continue
        retention = sum(int_score(score) >= KEEP_INT_SCORE for score in english) / len(english)
        result[lang] = {
            "threshold": calibrate_thresholds(retention, {lang: other})[lang],
            "en_retention_half_a": retention,
            "pairs_half_a": len(other),
        }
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
    return table


def decide(table: pd.DataFrame, half_b: pd.DataFrame) -> list[dict]:
    """Apply the two frozen rules. ``table`` is the retention of every slice, ``half_b`` that of Pralekha half B.

    - ``material_bias``: every slice against ``en_global``, same filter and variant.
    - ``recipe_acceptable`` (5 points, at matched quality): Indian English (``en_indian``, ``en_parliament``, PIB English
      pooled over languages) against ``en_global``; each Pralekha language against the English of the same documents on
      half B. As an extra comparison, ``en_indian`` and ``en_parliament`` against PIB English.
    """
    rows = []

    def add(rule, check, key, slice_name, lang, retention, reference, reference_retention):
        rows.append(
            {
                "rule": rule,
                "filter": key[0],
                "variant": key[1],
                "slice": slice_name,
                "lang": lang,
                "retention": round(float(retention), 6),
                "reference": reference,
                "reference_retention": round(float(reference_retention), 6),
                "result": bool(check(retention, reference_retention)),
            }
        )

    for key, group in table.groupby(["filter", "variant"], sort=False):
        by_slice = group.set_index("slice")
        pib = group[group["slice"].str.startswith("pralekha.en.")]
        pib_retention = pib["kept"].sum() / pib["n_docs"].sum() if len(pib) else None
        if "en_global" not in by_slice.index:
            continue
        reference = by_slice.loc["en_global", "retention"]
        for row in group[group["slice"] != "en_global"].itertuples():
            add("material_bias", material_bias, key, row.slice, row.lang, row.retention, "en_global", reference)
        indian = group[group["slice"].isin(["en_indian", "en_parliament"])]
        for row in indian.itertuples():
            add("recipe_acceptable", recipe_acceptable, key, row.slice, row.lang, row.retention, "en_global", reference)
            if pib_retention is not None:
                add(
                    "recipe_acceptable",
                    recipe_acceptable,
                    key,
                    row.slice,
                    row.lang,
                    row.retention,
                    "pralekha.en",
                    pib_retention,
                )
        if pib_retention is not None:
            add("recipe_acceptable", recipe_acceptable, key, "pralekha.en", "en", pib_retention, "en_global", reference)
    for key, group in half_b.groupby(["filter", "variant"], sort=False):
        by_slice = group.set_index("slice")
        for row in group[group["lang"] != "en"].itertuples():
            english = f"pralekha.en.{row.lang}"
            if english in by_slice.index:
                add(
                    "recipe_acceptable",
                    recipe_acceptable,
                    key,
                    row.slice,
                    row.lang,
                    row.retention,
                    f"{english} (half B)",
                    by_slice.loc[english, "retention"],
                )
    return rows


# ---------------------------------------------------------------------------------------------------------------- runs


def _write_json(path: Path, record: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def score(slices: Path, out: Path, *, device: str = "mps", batch: int = 32) -> None:
    """Score the slices of ``draw_slices`` and write stop words, scores, thresholds, retention and decisions to ``out``."""
    from bda.filters.datatrove_ref import DATATROVE_VERSION
    from bda.filters.edu import EduClassifier

    out.mkdir(parents=True, exist_ok=True)
    frames = {path.stem: pq.read_table(path).to_pandas() for path in sorted(slices.glob("*.parquet"))}
    manifests = {name: json.loads((slices / "manifests" / f"{name}.json").read_text()) for name in frames}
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
    timed("heuristics")

    classifier = EduClassifier(device=device, batch=batch)
    timed("load_classifier")
    scores = classifier.scores(list(docs["text"]))
    timed("classifier")
    pd.DataFrame({"doc_id": docs["doc_id"], "slice": docs["slice"], "score": scores}).to_parquet(
        out / "edu_scores.parquet"
    )
    inputs = {lang: classifier.input_shares(list(group["text"])) for lang, group in docs.groupby("lang")}
    _write_json(out / "edu_input.json", {"by_lang": inputs})
    timed("classifier_input_shares")

    thresholds = calibrate(docs, scores)
    _write_json(out / "thresholds.json", thresholds)
    edu = edu_rows(docs, scores, {lang: entry["threshold"] for lang, entry in thresholds.items()})
    rows = pd.concat([heuristics, edu], ignore_index=True)
    rows.to_parquet(out / "scores.parquet")
    table = retention_table(rows)
    half_b = retention_table(rows[(rows["half"] == "B") & rows["slice"].str.startswith("pralekha.")])
    table.to_csv(out / "retention.csv", index=False, float_format="%.6f")
    half_b.to_csv(out / "retention_half_b.csv", index=False, float_format="%.6f")
    setup = {
        "tag": "measured",
        "date": datetime.now(UTC).date().isoformat(),
        "device": device,
        "machine": f"{platform.system()} {platform.machine()}",
        "documents": len(docs),
        "datatrove": DATATROVE_VERSION,
        "classifier": f"{EDU_ID}@{EDU_REVISION}",
        "data": {
            name: {k: m[k] for k in ("hf_id", "revision", "sha256", "rows") if k in m} for name, m in manifests.items()
        },
        "seconds": seconds,
    }
    _write_json(out / "setup.json", setup)
    _write_json(
        out / "decision.json",
        {
            "tag": "measured",
            "rules": {
                "material_bias": "retention 15 points or more below en_global, same filter and variant (issue #6)",
                "recipe_acceptable": "retention within 5 points of the English reference, at matched quality (spec, E5)",
            },
            "not_covered": list(NOT_COVERED),
            "rows": decide(table, half_b),
        },
    )
    print(f"{len(docs):,} documents, {len(table)} retention rows -> {out}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E5: draw the slices, then score them.")
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("draw", help="stream the slices to parquet")
    draw.add_argument("--config", type=Path, required=True)
    draw.add_argument("--out", type=Path, required=True)
    draw.add_argument("--smoke", action="store_true", help="the small check of the config's `smoke` block")
    run = commands.add_parser("score", help="stop words, filters, calibration, retention, decisions")
    run.add_argument("--slices", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--device", default="mps")
    run.add_argument("--batch", type=int, default=32)
    args = parser.parse_args(argv)
    if args.command == "score":
        score(args.slices, args.out, device=args.device, batch=args.batch)
        return
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    smoke = cfg.pop("smoke", {})
    if args.smoke:
        cfg = {key: value | smoke.get(key, {}) if isinstance(value, dict) else value for key, value in cfg.items()}
    start = time.perf_counter()
    draw_slices(cfg, args.out / "slices")
    print(f"draw: {time.perf_counter() - start:,.0f} s", flush=True)


if __name__ == "__main__":
    main()

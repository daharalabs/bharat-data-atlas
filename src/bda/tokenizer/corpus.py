"""The tokenizer training corpus: 12 Indic languages, English, code, math and a small share of tool-call JSON.

``build_corpus`` writes one text file per part (``hi.txt`` ... ``en.txt``, ``code.<lang>.txt``, ``math.txt``,
``json.txt``), one document per line, with the newlines inside a document written as U+2028. A tokenizer trainer should
read the documents through ``read_corpus``, which turns them back into newlines; trained on the raw lines it would
learn U+2028 instead of the newline.

As a normalisation, ``\r\n``, ``\r`` and the separators U+2028 and U+2029 in a source are line breaks too, so they
come back from ``read_corpus`` as ``\n``, and a FLORES sentence between two of them is found.

The shares of the domains (Indic, English, code, math, JSON) are fixed, the same for every alpha; code is split
equally over its languages, one part each (``code.python`` ...). Only the Indic share is divided by the course's
temperature sampling, ``share_l ∝ size_l^alpha``, where ``size_l`` is FineWeb-2's published word count for the
language. Each part has one pool of
documents under the pool folder: the sample with FLORES lines and E3's documents left out, in a seeded order. Every
alpha takes a prefix of the same pool. On macOS a prefix is an APFS clone, truncated, so the alphas take no extra disk.

``python -m bda.tokenizer.corpus`` draws the samples for ``experiments/E4/corpus.yaml`` and builds every alpha.
The samples and the corpora stay under ``data/``; only the manifests are committed.

The code files take about 19 GB of reading. ``--code-request`` writes what is wanted, so that
``experiments/E4/gather_code_modal.py`` can read them near the Hub; a run then uses the candidates it brought back.
Without them, a run reads the files itself only with ``--read-code-here``.
"""

import argparse
import collections
import dataclasses
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

from bda.atlas.registry import load_registry
from bda.fetch.sample import SCHEMA, sample_source
from bda.tokenizer import e3
from bda.tokenizer.e2 import write_csv
from bda.tokenizer.flores import LANGS, load_flores

NEWLINE = "\u2028"  # stands for a newline inside a document
MANIFEST = "corpus_manifest.json"
TOTAL_CHARS = 3_000_000_000
_LINE_BREAK = re.compile(r"\r\n?|[\u2028\u2029]")
_WORKERS = 8  # code row groups read at once


def temperature_shares(sizes: dict, alpha: float, fixed: dict | None = None) -> dict:
    """``{name: share}`` with share ∝ ``size**alpha``, over what the ``fixed`` shares leave of 1."""
    fixed = fixed or {}
    weights = {name: size**alpha for name, size in sizes.items()}
    rest = (1 - sum(fixed.values())) / sum(weights.values())
    return {**{name: weight * rest for name, weight in weights.items()}, **fixed}


def _take(texts: list[str], target: int) -> list[str]:
    """``texts`` from the start, until the next one would pass ``target`` characters."""
    chars = 0
    for number, text in enumerate(texts):
        chars += len(text)
        if chars > target:
            return texts[:number]
    return texts


def pick_code(rows: list[dict], target: int, seed: int, exclude: set) -> list[str]:
    """About ``target`` characters of one language's files in a seeded order, leaving out the texts in ``exclude``."""
    texts = [text for text in (unicodedata.normalize("NFC", row["code"]) for row in rows) if text not in exclude]
    random.Random(seed).shuffle(texts)
    return _take(texts, target)


def gather_code(files: list[str], read: Callable[[str], list[dict]], names: list[str], licences: set[str], need: int,
                exclude: set, workers: int = _WORKERS) -> tuple[dict, list[str], dict]:
    """Read ``files`` in order until every language in ``names`` has ``need`` characters of files that pass E3's
    licence and quality filters and are not in ``exclude``, or none are left. Return the files kept per language,
    the files read and the drop counts. A language that has enough keeps no more.

    ``workers`` files are read at once; they are taken in the order given, so the result does not depend on it.
    """
    pools = {name: [] for name in names}
    dropped = {name: collections.Counter() for name in names}
    chars = dict.fromkeys(names, 0)
    seen, used, rest, pending = set(), [], iter(files), collections.deque()
    with ThreadPoolExecutor(workers) as executor:
        while short := [name for name in names if chars[name] < need]:
            pending.extend((file, executor.submit(read, file))
                           for file in itertools.islice(rest, workers - len(pending)))
            if not pending:
                break
            file, future = pending.popleft()
            rows = [row for row in future.result() if row["language"] in short and row["code"]
                    and unicodedata.normalize("NFC", row["code"]) not in exclude]
            before = {name: len(pools[name]) for name in short}
            e3.add_code_candidates({name: pools[name] for name in short}, seen, rows, licences, dropped)
            for name in short:
                chars[name] += sum(len(row["code"]) for row in pools[name][before[name]:])
            used.append(file)
            if len(used) % 25 == 0:
                print(f"code: {len(used)} row groups, " + ", ".join(f"{n} {c:,}" for n, c in chars.items()), flush=True)
        executor.shutdown(cancel_futures=True)
    return pools, used, dropped


def part_plan(cfg: dict, code_languages: list[str]) -> dict[str, dict]:
    """Every part of the corpus with its fixed ``share``, or for an Indic language its ``size_words``.

    ``cfg["shares"]`` weighs the domains; each weight is divided by their sum.
    """
    total = sum(cfg["shares"].values())
    shares = {domain: weight / total for domain, weight in cfg["shares"].items()}
    plan = {name: {"domain": "indic", "size_words": spec["words"]}
            for name, spec in cfg["streamed"].items() if "words" in spec}
    plan["en"] = {"domain": "en", "share": shares["en"]}
    plan["math"] = {"domain": "math", "share": shares["math"]}
    for key in code_languages:
        plan[f"code.{key}"] = {"domain": "code", "share": shares["code"] / len(code_languages)}
    plan["json"] = {"domain": "json", "share": shares["json"]}
    return plan


def pick_json(rows: list[dict], fields: list[str], seed: int, exclude: set, target: int) -> list[str]:
    """About ``target`` characters of tool-call rows in a seeded order, leaving out the texts in ``exclude``."""
    texts = [unicodedata.normalize("NFC", t) for t in e3.join_fields(rows, fields, "\n")]
    texts = [text for text in texts if text not in exclude]
    random.Random(seed).shuffle(texts)
    return _take(texts, target)


def flores_lines(root: Path) -> set[str]:
    """Every dev and devtest sentence of the 13 languages, NFC and stripped."""
    texts = load_flores(Path(root), list(LANGS))
    return {unicodedata.normalize("NFC", line).strip() for lines in texts.values() for line in lines}


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _texts(parquet: Path) -> Iterator[str]:
    for batch in pq.ParquetFile(parquet).iter_batches(1_000, columns=["text"]):
        yield from batch.column(0).to_pylist()


def _pool_key(part: dict, sample: dict, banned: set[str], seed: int) -> dict:
    exclude = part.get("exclude")
    key = {"sample_sha256": sample["sha256"], "seed": seed,
           "flores_sha256": hashlib.sha256("\n".join(sorted(banned)).encode()).hexdigest(),
           "exclude_sha256": _sha256(Path(exclude)) if exclude else None}
    if "e3_sha256" in part:  # the E3 documents left out when the sample was drawn
        key["e3_sha256"] = part["e3_sha256"]
    return key


def pool_part(name: str, part: dict, folder: Path, banned: set[str], seed: int) -> tuple[Path, dict, dict]:
    """The pool file of one part, its record and the manifest of its sample. A pool made before from the same
    sample, seed and exclusions is reused, and then the sample's parquet is not needed.

    ``part["sample"]`` is a parquet file with a ``text`` column and its ``.manifest.json``. Lines that equal a
    FLORES sentence are removed, then documents left empty. ``part["exclude"]`` is a parquet file whose documents
    are left out.
    """
    parquet = Path(part["sample"])
    sample = _read_json(parquet.with_suffix(".manifest.json"))
    pool, meta = folder / f"{name}.txt", folder / f"{name}.pool.json"
    key = _pool_key(part, sample, banned, seed)
    record = _read_json(meta)
    if record and pool.exists() and pool.stat().st_size == record["bytes"] and record["key"] == key:
        return pool, record, sample
    if _sha256(parquet) != sample["sha256"]:
        raise ValueError(f"{name}: the sample does not match the sha256 in its manifest")
    excluded = set(_texts(Path(part["exclude"]))) if part.get("exclude") else set()
    lines, counts = [], collections.Counter()
    for text in _texts(parquet):
        if text in excluded:
            counts["excluded"] += 1
            continue
        parts = _LINE_BREAK.sub("\n", text).split("\n")
        kept = [line for line in parts if unicodedata.normalize("NFC", line).strip() not in banned]
        counts["flores"] += len(parts) - len(kept)
        document = NEWLINE.join(kept)
        if document.strip():
            lines.append(document)
        else:
            counts["empty"] += 1
    random.Random(f"{seed}:{name}").shuffle(lines)
    folder.mkdir(parents=True, exist_ok=True)
    part_file = pool.with_name(pool.name + ".tmp")
    with part_file.open("w", encoding="utf-8", newline="\n") as file:
        file.writelines(line + "\n" for line in lines)
    part_file.replace(pool)
    record = {"key": key, "docs": len(lines), "chars": sum(map(len, lines)), "bytes": pool.stat().st_size,
              "flores_lines_dropped": counts["flores"], "docs_dropped_empty": counts["empty"],
              "docs_excluded": counts["excluded"]}
    _write_json(meta, record)
    return pool, record, sample


def _prefix(pool: Path, target: int, out: Path) -> dict:
    """Write the first documents of ``pool``, up to ``target`` characters, to ``out``."""
    docs = chars = size = 0
    digest = hashlib.sha256()
    exhausted = True
    with pool.open("rb") as file:
        for line in file:
            length = len(line.decode()) - 1
            if chars + length > target:
                exhausted = False
                break
            docs, chars, size = docs + 1, chars + length, size + len(line)
            digest.update(line)
    out.unlink(missing_ok=True)
    if sys.platform == "darwin":
        subprocess.run(["cp", "-c", str(pool), str(out)], check=True)  # an APFS clone shares the pool's blocks
    else:
        shutil.copyfile(pool, out)
    os.truncate(out, size)
    return {"docs": docs, "chars": chars, "bytes": size, "sha256": digest.hexdigest(), "pool_exhausted": exhausted}


def _source_record(sample: dict) -> dict:
    """The sample's manifest for the corpus manifest, a long file list reduced to its length."""
    record = {key: value for key, value in sample.items() if key != "filters"}
    if len(record.get("files", [])) > 100:  # FineWeb-Edu has thousands
        record["files"] = f"{len(record['files'])} files"
    return record


def build_corpus(spec: dict, out: Path, *, alpha: float, total_chars: int = TOTAL_CHARS, seed: int = 1234) -> Path:
    """Write the corpus for one ``alpha`` into ``out``, with ``corpus_manifest.json``, and return ``out``.

    ``spec`` has ``flores`` (the folder FLORES was fetched into), ``pool`` (where the pools are kept) and ``parts``:
    ``{name: {"sample": parquet, "share": float}}`` for a fixed share, or with ``"size_words"`` instead, a published
    size, for the parts that divide what the fixed shares leave; optionally ``"domain"`` and ``"exclude"`` (see
    ``pool_part``). ``spec["size_source"]`` and ``spec["domain_weights"]``, if given, are copied into the manifest. The same samples and ``seed`` give the same files. A part whose
    pool has fewer characters than its share keeps them all and is marked ``pool_exhausted``.
    """
    parts, out = spec["parts"], Path(out)
    fixed = {name: part["share"] for name, part in parts.items() if "share" in part}
    sizes = {name: part["size_words"] for name, part in parts.items() if "share" not in part}
    shares = temperature_shares(sizes, alpha, fixed)
    banned = flores_lines(spec["flores"])
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)
    records = {}
    for name, part in parts.items():
        pool, pooled, sample = pool_part(name, part, Path(spec["pool"]), banned, seed)
        target = round(shares[name] * total_chars)
        records[name] = {
            "target_share": shares[name], "target_chars": target, **_prefix(pool, target, out / f"{name}.txt"),
            "domain": part.get("domain"), "fixed_share": "share" in part, "size_words": sizes.get(name),
            "size_tag": "published" if name in sizes else None,
            "flores_lines_dropped": pooled["flores_lines_dropped"],
            "docs_dropped_empty": pooled["docs_dropped_empty"], "docs_excluded": pooled["docs_excluded"],
            "pool_docs": pooled["docs"], "pool_chars": pooled["chars"], "source": _source_record(sample),
        }
    written = sum(record["chars"] for record in records.values())
    for record in records.values():
        record["share"] = record["chars"] / written
    manifest = {
        "alpha": alpha, "total_chars_wanted": total_chars, "chars": written,
        "bytes": sum(record["bytes"] for record in records.values()), "seed": seed,
        "domain_weights": spec.get("domain_weights"), "size_source": spec.get("size_source"),
        "flores_sentences": len(banned),
        "flores_lines_dropped": sum(record["flores_lines_dropped"] for record in records.values()),
        "newline_in_document": "U+2028", "parts": records,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_json(out / MANIFEST, manifest)
    return out


def read_corpus(out: Path) -> Iterator[str]:
    """Every document of a corpus, part by part, with its newlines back."""
    out = Path(out)
    for name in _read_json(out / MANIFEST)["parts"]:
        with (out / f"{name}.txt").open(encoding="utf-8", newline="\n") as file:
            for line in file:
                yield line.removesuffix("\n").replace(NEWLINE, "\n")


# The rest draws the samples for experiments/E4/corpus.yaml.


def _save_sample(parquet: Path, texts: list[str], record: dict) -> None:
    parquet.parent.mkdir(parents=True, exist_ok=True)
    columns = {"doc_id": [hashlib.sha256(f"{record['source_id']}\x00{t}".encode()).hexdigest()[:16] for t in texts],
               "text": texts, "source_id": [record["source_id"]] * len(texts), "lang": [None] * len(texts)}
    part = parquet.with_name(parquet.name + ".tmp")
    pq.write_table(pa.table(columns, schema=SCHEMA), part)
    _write_json(parquet.with_suffix(".manifest.json"),
                {**record, "rows": len(texts), "chars": sum(map(len, texts)), "sha256": _sha256(part)})
    part.replace(parquet)


def _usable(name: str, part: dict, pool: Path, expected: dict, target: int, seed: int, banned: set[str]) -> bool:
    """Whether the sample drawn before has these settings, is large enough and can still give its pool."""
    parquet = Path(part["sample"])
    sample = _read_json(parquet.with_suffix(".manifest.json"))
    if not sample or any(sample.get(k) != v for k, v in expected.items()) or sample["max_chars"] < target:
        return False
    if parquet.exists() and _sha256(parquet) == sample["sha256"]:
        return True
    record = _read_json(pool / f"{name}.pool.json")
    return bool(record) and (pool / f"{name}.txt").exists() and record["key"] == _pool_key(part, sample, banned, seed)


def _require(data: Path, results: Path, stem: str) -> tuple[Path, str]:
    """The documents of one E3 sample and their sha256, checked against E3's committed manifest."""
    path, manifest = data / f"{stem}.parquet", _read_json(results / f"manifests/{stem}.manifest.json")
    if manifest is None or not path.exists():
        raise FileNotFoundError(f"{path}: run experiments/E3/run.sh first, its documents are left out of the corpus")
    if _sha256(path) != manifest["sha256"]:
        raise ValueError(f"{path}: the sha256 is not the one in E3's manifest; run experiments/E3/run.sh again")
    return path, manifest["sha256"]


def _e3_code_sha256(code: dict, data: Path, results: Path) -> dict[str, str]:
    return {key: _require(data, results, f"code.{key}")[1] for key in code["languages"]}


def _code_row_group(cfg: dict, file: str, seed: int) -> list[dict]:
    def once() -> list[dict]:
        return e3.with_retries(lambda: e3._row_group(cfg["hf_id"], cfg["revision"], file, seed, cfg["field"]), file)

    return e3.with_retries(once, file)  # hundreds of reads: ride out a network that is away for some minutes


def save_candidates(path: Path, pools: dict[str, list[dict]], record: dict) -> None:
    """Write gathered code files to ``path`` and ``record``, what they were gathered with, beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [(name, row["code"]) for name, pool in pools.items() for row in pool]
    table = pa.table({"language": pa.array([r[0] for r in rows], pa.string()),
                      "code": pa.array([r[1] for r in rows], pa.string())})
    pq.write_table(table, path, compression="zstd", compression_level=12)
    _write_json(path.with_suffix(".json"), record)


def load_candidates(path: Path, settings: dict, need: int) -> tuple[dict, dict] | None:
    """The gathered files per language and their record, or None if there are none made with ``settings`` for at
    least ``need`` characters per language.
    """
    record = _read_json(path.with_suffix(".json"))
    if not path.exists() or not record or record["need"] < need:
        return None
    if any(record.get(key) != value for key, value in settings.items()):
        return None
    pools = collections.defaultdict(list)
    for row in pq.read_table(path).to_pylist():
        pools[row["language"]].append({"code": row["code"]})
    return dict(pools), record


def code_request(cfg: dict, root: Path) -> dict:
    """What to read for the code parts: the E3 source's files that E3 did not read, in a seeded order, and how many
    characters each language needs.
    """
    code = yaml.safe_load((root / cfg["e3"]["sources"]).read_text(encoding="utf-8"))["code"]
    seed, e3_results = cfg["code"]["seed"], root / cfg["e3"]["results"]
    e3_sha256 = _e3_code_sha256(code, root / cfg["e3"]["data"], e3_results)
    records = [_read_json(e3_results / f"manifests/code.{key}.manifest.json") for key in code["languages"]]
    e3_files = {file for record in records for file in record["files"]}
    files = e3.with_retries(lambda: HfApi().list_repo_files(code["hf_id"], repo_type="dataset",
                                                            revision=code["revision"]), code["hf_id"])
    files = sorted(f for f in files if f.startswith(f"data/{code['split']}-") and f.endswith(".parquet"))
    files = [f for f in files if f not in e3_files]
    random.Random(seed).shuffle(files)
    share = part_plan(cfg, list(code["languages"]))[f"code.{next(iter(code['languages']))}"]["share"]
    return {"code": code, "files": files, "e3_files_left_out": len(e3_files),
            "names": [lang["name"] for lang in code["languages"].values()],
            "need": math.ceil(share * cfg["total_chars"] * cfg["margin"]),
            "settings": {"hf_id": code["hf_id"], "revision": code["revision"], "seed": seed,
                         "licences_kept": sorted(code["licences_kept"]), "filters": e3.FILTERS,
                         "e3_sha256": e3_sha256}}


def gather_request(request: dict, exclude: set, workers: int = _WORKERS) -> tuple[dict, dict]:
    """Read what ``code_request`` asked for. Return the files per language and the record of the reading."""
    code, seed = request["code"], request["settings"]["seed"]
    pools, used, dropped = gather_code(request["files"], lambda file: _code_row_group(code, file, seed),
                                       request["names"], set(code["licences_kept"]), request["need"], exclude, workers)
    return pools, {**request["settings"], "need": request["need"], "files": used,
                   "e3_files_left_out": request["e3_files_left_out"],
                   "dropped_while_reading": {name: dict(sorted(c.items())) for name, c in dropped.items()}}


def _draw_code(cfg: dict, data: Path, root: Path, parts: dict, targets: dict, expected: dict,
               read_here: bool = False) -> None:
    """A sample per code language, from the candidates in ``data`` if there are any, else, with ``read_here``, from
    files read on this machine.
    """
    request = code_request(cfg, root)  # checks E3's documents against their manifests
    code, seed = request["code"], request["settings"]["seed"]
    e3_data = root / cfg["e3"]["data"]
    e3_texts = {t for key in code["languages"] for t in _texts(e3_data / f"code.{key}.parquet")}
    need = max(targets[f"code.{key}"] for key in code["languages"])
    cached = load_candidates(data / "code_candidates.parquet", request["settings"], need)
    if not cached and not read_here:
        raise SystemExit(
            f"Drawing the code parts here downloads about 19 GB from {code['hf_id']}. Pass --read-code-here to do "
            "that, or fetch the files with experiments/E4/gather_code_modal.py first.")
    pools, gathered = cached or gather_request({**request, "need": need}, e3_texts)
    for key, lang in code["languages"].items():
        part = f"code.{key}"
        candidates = pools.get(lang["name"], [])
        texts = pick_code(candidates, targets[part], seed, e3_texts)
        record = {**expected[part], "source_id": code["id"], "max_chars": targets[part],
                  "row_groups_read": len(gathered["files"]), "e3_files_left_out": gathered["e3_files_left_out"],
                  "candidate_chars": sum(len(row["code"]) for row in candidates),
                  "dropped_while_reading": gathered["dropped_while_reading"].get(lang["name"], {}),
                  "read_on": gathered.get("read_on", "this machine"), "files": gathered["files"],
                  "filters": e3.FILTERS}
        _save_sample(Path(parts[part]["sample"]), texts, record)


def _json_rows(cfg: dict) -> list[dict]:
    file = e3.with_retries(lambda: hf_hub_download(cfg["hf_id"], cfg["file"], repo_type="dataset",
                                                   revision=cfg["revision"]), cfg["hf_id"])
    return json.loads(Path(file).read_text(encoding="utf-8"))


def fetch(cfg: dict, data: Path, root: Path, read_code_here: bool = False) -> dict:
    """Draw every sample and make its pool. Return the spec for ``build_corpus``."""
    seed, total = cfg["seed"], cfg["total_chars"]
    samples, pool = data / "samples", data / "pool"
    e3_data, e3_results = root / cfg["e3"]["data"], root / cfg["e3"]["results"]
    e3_cfg = yaml.safe_load((root / cfg["e3"]["sources"]).read_text(encoding="utf-8"))
    code_cfg, json_cfg = e3_cfg["code"], e3_cfg["agentic"]
    registry = {source.id: source for source in load_registry(root / cfg["registry"])}
    banned = flores_lines(root / cfg["flores"])

    parts = part_plan(cfg, list(code_cfg["languages"]))
    expected = {}
    for name, spec in cfg["streamed"].items():
        lang = spec.get("lang")
        stem = spec["source"] if lang is None else f"{spec['source']}.{lang}"
        parts[name]["sample"] = str(samples / f"{stem}.parquet")
        expected[name] = {"revision": spec["revision"], "seed": spec.get("seed", seed), "lang": lang}
    parts["math"]["exclude"] = str(_require(e3_data, e3_results, "finemath")[0])
    code_sha256 = _e3_code_sha256(code_cfg, e3_data, e3_results)
    calls, calls_sha256 = _require(e3_data, e3_results, f"{json_cfg['id']}.calls")
    # the code and json samples leave out what E3 measured, so a new E3 draw makes them stale
    for key, lang in code_cfg["languages"].items():
        parts[f"code.{key}"] |= {"sample": str(samples / f"code.{key}.parquet"), "e3_sha256": code_sha256}
        expected[f"code.{key}"] = {"hf_id": code_cfg["hf_id"], "revision": code_cfg["revision"],
                                   "seed": cfg["code"]["seed"], "language": lang["name"], "filters": e3.FILTERS,
                                   "e3_sha256": code_sha256}
    parts["json"] |= {"sample": str(samples / "json.parquet"), "e3_sha256": calls_sha256}
    expected["json"] = {"hf_id": json_cfg["hf_id"], "revision": json_cfg["revision"], "seed": seed,
                        "fields": cfg["json"]["fields"], "e3_sha256": calls_sha256}

    sizes = {name: part["size_words"] for name, part in parts.items() if "size_words" in part}
    fixed = {name: part["share"] for name, part in parts.items() if "share" in part}
    by_alpha = [temperature_shares(sizes, a, fixed) for a in cfg["alphas"]]
    targets = {name: math.ceil(max(s[name] for s in by_alpha) * total * cfg["margin"]) for name in parts}
    print("pool targets: " + ", ".join(f"{n} {t:,}" for n, t in targets.items()), flush=True)

    for name, part in parts.items():
        parquet = Path(part["sample"])
        if not _usable(name, part, pool, expected[name], targets[name], seed, banned):
            print(f"{name}: drawing up to {targets[name]:,} characters", flush=True)
            if part["domain"] == "code":  # one pass over the files draws every code language
                _draw_code(cfg, data, root, parts, targets, expected, read_code_here)
            elif name == "json":
                rows = _json_rows(json_cfg)
                used = set(_texts(calls))
                texts = pick_json(rows, cfg["json"]["fields"], seed, used, targets[name])
                every = pick_json(rows, cfg["json"]["fields"], seed, used, sys.maxsize)
                record = {**expected[name], "source_id": json_cfg["id"], "files": [json_cfg["file"]],
                          "max_chars": targets[name], "rows_in_source": len(rows), "rows_not_in_e3": len(every),
                          "chars_not_in_e3": sum(map(len, every))}
                _save_sample(parquet, texts, record)
            else:
                spec = cfg["streamed"][name]
                source = registry[spec["source"]]
                source = dataclasses.replace(source, sample={**source.sample, "revision": spec["revision"]})
                e3.with_retries(
                    lambda source=source, spec=spec, name=name: sample_source(
                        source, samples, lang=spec.get("lang"), max_chars=targets[name],
                        seed=expected[name]["seed"]), name)
        _, pooled, _ = pool_part(name, part, pool, banned, seed)
        parquet.unlink(missing_ok=True)  # the pool holds the same text
        print(f"{name}: pool of {pooled['docs']:,} documents, {pooled['chars']:,} characters, "
              f"{pooled['flores_lines_dropped']} FLORES lines dropped", flush=True)
    return {"flores": str(root / cfg["flores"]), "pool": str(pool), "parts": parts,
            "size_source": cfg["indic_size_source"], "domain_weights": cfg["shares"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, default=Path("experiments/E4"), help="experiment folder")
    parser.add_argument("--data", type=Path, default=Path("data/E4"), help="where samples and corpora are kept")
    parser.add_argument("--code-request", type=Path, help="only write what to read for the code parts, to this file")
    parser.add_argument("--read-code-here", action="store_true",
                        help="read the code files on this machine (about 19 GB) if they are not there yet")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((args.exp / "corpus.yaml").read_text(encoding="utf-8"))
    if args.code_request:
        _write_json(args.code_request, code_request(cfg, Path()))
        return 0
    spec = fetch(cfg, args.data, Path(), args.read_code_here)
    results = args.exp / "results"
    rows = []
    for alpha in cfg["alphas"]:
        out = build_corpus(spec, args.data / f"alpha{alpha}", alpha=alpha, total_chars=cfg["total_chars"],
                           seed=cfg["seed"])
        manifest = _read_json(out / MANIFEST)
        _write_json(results / f"manifests/alpha{alpha}.{MANIFEST}", manifest)
        rows += [{"alpha": alpha, "part": name, "domain": record["domain"], "size_words": record["size_words"] or "",
                  "size_tag": record["size_tag"] or "", "target_share": round(record["target_share"], 6),
                  "share": round(record["share"], 6), "chars": record["chars"], "docs": record["docs"],
                  "bytes": record["bytes"], "flores_lines_dropped_in_pool": record["flores_lines_dropped"],
                  "tag": "measured"}
                 for name, record in manifest["parts"].items()]
        print(f"alpha {alpha}: {manifest['chars']:,} characters, {manifest['bytes']:,} bytes in {out}", flush=True)
    write_csv(results / "corpus_shares.csv", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

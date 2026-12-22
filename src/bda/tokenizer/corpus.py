"""The tokenizer training corpus: 12 Indic languages, English, code, math and a small share of tool-call JSON.

``build_corpus`` writes one text file per part (``hi.txt`` ... ``en.txt``, ``code.txt``, ``math.txt``, ``json.txt``),
one document per line, with the newlines inside a document written as U+2028. A tokenizer trainer should read the
documents through ``read_corpus``, which turns them back into newlines; trained on the raw lines it would learn U+2028
instead of the newline.

Shares follow the course's temperature sampling, ``share_l ∝ size_l^alpha``, where ``size_l`` is the characters the
source has for that part (an estimate from the sizes of its files), after any fixed share. Each part has one pool of
documents under the pool folder: the sample with FLORES lines and E3's documents left out, in a seeded order. Every
alpha takes a prefix of the same pool. On macOS a prefix is an APFS clone, truncated, so the alphas take no extra disk.

``python -m bda.tokenizer.corpus`` draws the samples for ``experiments/E4/corpus.yaml`` and builds every alpha.
The samples and the corpora stay under ``data/``; only the manifests are committed.
"""

import argparse
import collections
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

from bda.atlas.registry import load_registry
from bda.fetch.sample import SCHEMA, sample_source
from bda.tokenizer import e3
from bda.tokenizer.e2 import write_csv
from bda.tokenizer.flores import LANGS, load_flores

NEWLINE = "\u2028"  # stands for a newline inside a document
MANIFEST = "corpus_manifest.json"
TOTAL_CHARS = 3_000_000_000
_LINE_BREAK = re.compile(r"\r\n?")
_PROBE_FILES = 8  # parquet footers read to estimate the characters a source has
_PROBE_ROWS = 2_000  # rows read to measure UTF-8 bytes per character
_PROBE_GROUPS = 4  # code row groups read to measure the share of characters that passes the filters


def temperature_shares(sizes: dict, alpha: float, fixed: dict | None = None) -> dict:
    """``{name: share}`` with share ∝ ``size**alpha``, over what the ``fixed`` shares leave of 1."""
    fixed = fixed or {}
    weights = {name: size**alpha for name, size in sizes.items()}
    rest = (1 - sum(fixed.values())) / sum(weights.values())
    return {**{name: weight * rest for name, weight in weights.items()}, **fixed}


def balanced_quotas(available: dict, total: int) -> dict:
    """Equal quotas that add up to ``total``; a language with less than its quota gives all it has to the others."""
    quotas, left = {}, total
    for position, (name, size) in enumerate(sorted(available.items(), key=lambda item: (item[1], item[0]))):
        quotas[name] = min(size, left // (len(available) - position))
        left -= quotas[name]
    return quotas


def _take(texts: list[str], target: int) -> list[str]:
    """``texts`` from the start, until the next one would pass ``target`` characters."""
    chars = 0
    for number, text in enumerate(texts):
        chars += len(text)
        if chars > target:
            return texts[:number]
    return texts


def pick_code(pools: dict[str, list[dict]], target: int, seed: int, exclude: set) -> tuple[list[str], dict]:
    """About ``target`` characters of code, balanced over the languages as far as the candidates allow, mixed."""
    candidates = {}
    for language, rows in pools.items():
        texts = [t for t in (unicodedata.normalize("NFC", row["code"]) for row in rows) if t not in exclude]
        random.Random(f"{seed}:{language}").shuffle(texts)
        candidates[language] = texts
    quotas = balanced_quotas({name: sum(map(len, texts)) for name, texts in candidates.items()}, target)
    chosen = {name: _take(texts, quotas[name]) for name, texts in candidates.items()}
    mixed = [text for texts in chosen.values() for text in texts]
    random.Random(seed).shuffle(mixed)
    return mixed, {name: sum(map(len, texts)) for name, texts in chosen.items()}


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
    return {"sample_sha256": sample["sha256"], "seed": seed,
            "flores_sha256": hashlib.sha256("\n".join(sorted(banned)).encode()).hexdigest(),
            "exclude_sha256": _sha256(Path(exclude)) if exclude else None}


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
    ``{name: {"sample": parquet, "available_chars": int}}``, or with ``"share"`` instead for a fixed share, and
    optionally ``"exclude"`` (see ``pool_part``). The same samples and ``seed`` give the same files. A part whose
    pool has fewer characters than its share keeps them all and is marked ``pool_exhausted``.
    """
    parts, out = spec["parts"], Path(out)
    fixed = {name: part["share"] for name, part in parts.items() if "share" in part}
    sizes = {name: part["available_chars"] for name, part in parts.items() if "share" not in part}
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
            "available_chars": part.get("available_chars"), "fixed_share": "share" in part,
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


def available_chars(hf_id: str, revision: str, folder: str, field: str) -> dict:
    """An estimate of the characters in column ``field`` of the parquet files under ``folder``.

    The bytes of every file, times the uncompressed bytes of the column per byte of file (from the footers of up to
    ``_PROBE_FILES`` files spread over the folder), over the UTF-8 bytes per character of the first rows of one.
    """
    tree = HfApi().list_repo_tree(hf_id, path_in_repo=folder, repo_type="dataset", revision=revision, recursive=True)
    files = sorted((f.path, f.size) for f in tree if f.path.endswith(".parquet"))
    step = max(len(files) / _PROBE_FILES, 1)
    probed = [files[int(i * step)] for i in range(min(len(files), _PROBE_FILES))]
    text_bytes = file_bytes = 0
    per_char = None
    for path, size in probed:
        with HfFileSystem().open(f"datasets/{hf_id}@{revision}/{path}", "rb") as handle:
            parquet = pq.ParquetFile(handle, pre_buffer=False, buffer_size=1 << 20)
            column = parquet.schema_arrow.names.index(field)
            meta = parquet.metadata
            text_bytes += sum(meta.row_group(g).column(column).total_uncompressed_size
                              for g in range(meta.num_row_groups))
            file_bytes += size
            if per_char is None:
                batch = next(parquet.iter_batches(_PROBE_ROWS, columns=[field], use_threads=False))
                texts = [t for t in batch.column(0).to_pylist() if t]
                per_char = sum(len(t.encode()) for t in texts) / sum(map(len, texts))
    total = sum(size for _, size in files)
    return {"chars": int(total * text_bytes / file_bytes / per_char), "files": len(files), "file_bytes": total,
            "files_probed": len(probed), "text_bytes_per_file_byte": round(text_bytes / file_bytes, 4),
            "utf8_bytes_per_char": round(per_char, 4), "tag": "estimate"}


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


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path}: run experiments/E3/run.sh first, its documents are left out of the corpus")
    return path


class _Code:
    """Code for the corpus, from parquet files of the E3 source that E3 did not read."""

    def __init__(self, cfg: dict, e3_data: Path, e3_results: Path, seed: int):
        self.cfg, self.seed = cfg, seed
        records = [_read_json(_require(e3_results / f"manifests/code.{key}.manifest.json")) for key in cfg["languages"]]
        e3_files = {file for record in records for file in record["files"]}
        self.e3_texts = {t for key in cfg["languages"] for t in _texts(_require(e3_data / f"code.{key}.parquet"))}
        files = e3.with_retries(lambda: HfApi().list_repo_files(cfg["hf_id"], repo_type="dataset",
                                                                revision=cfg["revision"]), cfg["hf_id"])
        files = sorted(f for f in files if f.startswith(f"data/{cfg['split']}-") and f.endswith(".parquet"))
        files = [f for f in files if f not in e3_files]
        random.Random(seed).shuffle(files)
        self.files, self.e3_files = files, len(e3_files)
        names = [lang["name"] for lang in cfg["languages"].values()]
        self.pools = {name: [] for name in names}
        self.dropped = {name: collections.Counter() for name in names}
        self.seen, self.read, self.raw_chars, self.kept_chars = set(), [], 0, 0

    def read_group(self) -> None:
        cfg, file = self.cfg, self.files[len(self.read)]
        rows = e3.with_retries(
            lambda: e3._row_group(cfg["hf_id"], cfg["revision"], file, self.seed, cfg["field"]), file)
        before = {name: len(pool) for name, pool in self.pools.items()}
        e3.add_code_candidates(self.pools, self.seen, rows, set(cfg["licences_kept"]), self.dropped)
        self.raw_chars += sum(len(row["code"] or "") for row in rows)
        self.kept_chars += sum(len(row["code"]) for name, pool in self.pools.items() for row in pool[before[name]:])
        self.read.append(file)
        print(f"code: {len(self.read)} row groups, {self.kept_chars:,} characters kept", flush=True)

    def available(self) -> dict:
        while len(self.read) < _PROBE_GROUPS:
            self.read_group()
        estimate = available_chars(self.cfg["hf_id"], self.cfg["revision"], "data", self.cfg["field"])
        kept = self.kept_chars / self.raw_chars
        return {**estimate, "raw_chars": estimate["chars"], "kept_fraction": round(kept, 4),
                "chars": int(estimate["chars"] * kept)}

    def sample(self, parquet: Path, target: int, expected: dict) -> None:
        # 1.5 times the target, so that the languages with few files have something to choose from
        while self.kept_chars < 1.5 * target:
            self.read_group()
        texts, by_language = pick_code(self.pools, target, self.seed, self.e3_texts)
        record = {**expected, "source_id": self.cfg["id"], "max_chars": target, "row_groups_read": len(self.read),
                  "e3_files_left_out": self.e3_files, "chars_by_language": by_language,
                  "dropped": {name: dict(sorted(c.items())) for name, c in self.dropped.items()},
                  "files": self.read, "filters": e3.FILTERS}
        _save_sample(parquet, texts, record)


def _json_rows(cfg: dict) -> list[dict]:
    file = e3.with_retries(lambda: hf_hub_download(cfg["hf_id"], cfg["file"], repo_type="dataset",
                                                   revision=cfg["revision"]), cfg["hf_id"])
    return json.loads(Path(file).read_text(encoding="utf-8"))


def fetch(cfg: dict, data: Path, root: Path) -> tuple[dict, dict]:
    """Draw every sample and make its pool. Return the spec for ``build_corpus`` and the size estimates."""
    seed, total = cfg["seed"], cfg["total_chars"]
    samples, pool = data / "samples", data / "pool"
    e3_data, e3_results = root / cfg["e3"]["data"], root / cfg["e3"]["results"]
    e3_cfg = yaml.safe_load((root / cfg["e3"]["sources"]).read_text(encoding="utf-8"))
    registry = {source.id: source for source in load_registry(root / cfg["registry"])}
    banned = flores_lines(root / cfg["flores"])

    parts, expected = {}, {}
    for name, spec in cfg["streamed"].items():
        lang = spec.get("lang")
        stem = spec["source"] if lang is None else f"{spec['source']}.{lang}"
        parts[name] = {"sample": str(samples / f"{stem}.parquet")}
        expected[name] = {"revision": spec["revision"], "seed": spec.get("seed", seed), "lang": lang}
    parts["math"]["exclude"] = str(_require(e3_data / "finemath.parquet"))
    code_cfg, json_cfg = e3_cfg["code"], e3_cfg["agentic"]
    code_seed = cfg["code"]["seed"]
    parts["code"] = {"sample": str(samples / "code.parquet")}
    expected["code"] = {"hf_id": code_cfg["hf_id"], "revision": code_cfg["revision"], "seed": code_seed,
                        "filters": e3.FILTERS}
    parts["json"] = {"sample": str(samples / "json.parquet"), "share": cfg["json"]["share"]}
    expected["json"] = {"hf_id": json_cfg["hf_id"], "revision": json_cfg["revision"], "seed": seed,
                        "fields": cfg["json"]["fields"]}

    sizes_file = data / "available.json"
    sizes = _read_json(sizes_file) or {}
    code = None
    for name in [*cfg["streamed"], "code"]:
        revision = expected[name]["revision"]
        if sizes.get(name, {}).get("revision") == revision:
            continue
        if name == "code":
            code = _Code(code_cfg, e3_data, e3_results, code_seed)
            estimate = code.available()
        else:
            spec = cfg["streamed"][name]
            source = registry[spec["source"]]
            estimate = e3.with_retries(
                lambda source=source, spec=spec: available_chars(source.hf_id, spec["revision"], spec["folder"],
                                                                 source.sample["text_field"]), name)
        sizes[name] = {**estimate, "revision": revision}
        _write_json(sizes_file, sizes)
        print(f"{name}: about {estimate['chars']:,} characters available", flush=True)
    for name, estimate in sizes.items():
        parts[name]["available_chars"] = estimate["chars"]

    fixed = {"json": cfg["json"]["share"]}
    by_alpha = [temperature_shares({n: sizes[n]["chars"] for n in parts if n != "json"}, a, fixed)
                for a in cfg["alphas"]]
    targets = {name: math.ceil(max(s[name] for s in by_alpha) * total * cfg["margin"]) for name in parts}
    print("pool targets: " + ", ".join(f"{n} {t:,}" for n, t in targets.items()), flush=True)

    for name, part in parts.items():
        parquet = Path(part["sample"])
        if not _usable(name, part, pool, expected[name], targets[name], seed, banned):
            print(f"{name}: drawing up to {targets[name]:,} characters", flush=True)
            if name == "code":
                code = code or _Code(code_cfg, e3_data, e3_results, code_seed)
                code.sample(parquet, targets[name], expected[name])
            elif name == "json":
                rows = _json_rows(json_cfg)
                used = set(_texts(_require(e3_data / f"{json_cfg['id']}.calls.parquet")))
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
    return {"flores": str(root / cfg["flores"]), "pool": str(pool), "parts": parts}, sizes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, default=Path("experiments/E4"), help="experiment folder")
    parser.add_argument("--data", type=Path, default=Path("data/E4"), help="where samples and corpora are kept")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((args.exp / "corpus.yaml").read_text(encoding="utf-8"))
    spec, sizes = fetch(cfg, args.data, Path())
    results = args.exp / "results"
    _write_json(results / "available_chars.json", sizes)
    rows = []
    for alpha in cfg["alphas"]:
        out = build_corpus(spec, args.data / f"alpha{alpha}", alpha=alpha, total_chars=cfg["total_chars"],
                           seed=cfg["seed"])
        manifest = _read_json(out / MANIFEST)
        _write_json(results / f"manifests/alpha{alpha}.{MANIFEST}", manifest)
        rows += [{"alpha": alpha, "part": name, "available_chars": record["available_chars"] or "",
                  "target_share": round(record["target_share"], 6),
                  "input_tag": "" if record["fixed_share"] else "estimate",  # of the two columns before
                  "share": round(record["share"], 6), "chars": record["chars"], "docs": record["docs"],
                  "bytes": record["bytes"], "flores_lines_dropped_in_pool": record["flores_lines_dropped"],
                  "tag": "measured"}
                 for name, record in manifest["parts"].items()]
        print(f"alpha {alpha}: {manifest['chars']:,} characters, {manifest['bytes']:,} bytes in {out}", flush=True)
    write_csv(results / "corpus_shares.csv", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""E3: fertility by domain (code, math, science, agentic) for every registry tokenizer.

Each domain has its own unit, set in ``experiments/E3/sources.yaml``: code lexemes, LaTeX lexemes, words or JSON
lexemes (see ``bda.tokenizer.units``). Fertility is comparable between tokenizers within one domain, not between
domains. HumanEval, MBPP and GSM8K are evaluation sets: only their tokens per character are measured, their text
is read from the Hugging Face cache and nothing is written under ``data/``.

Samples go to ``data/E3`` (never committed) and are reused while their manifest still describes them. Only the
results CSV, the manifests and the figure are committed.
"""
import argparse
import dataclasses
import hashlib
import json
import random
import sys
import time
import unicodedata
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, String

from bda.atlas.registry import Source
from bda.fetch.sample import SCHEMA, read_sample, sample_source
from bda.figures import domain_fertility
from bda.tokenizer.e2 import write_csv
from bda.tokenizer.fertility import fertility
from bda.tokenizer.registry import TOKENIZERS, ResolvedCounter, load_counter

ATTEMPTS = 5
TOLERANCE = 5e-5  # the published values have four decimals
CODE_COLUMNS = ("code", "language", "license", "repo_name")
TOTALS = ("tokens", "units", "docs", "skipped", "chars")
# Markup that GitHub files under a programming language by extension: above all Qt translation XML, named *.ts
MARKUP_STARTS = ("<?xml", "<!DOCTYPE", "<TS ")


def with_retries(action: Callable, what: str):
    """``action()``, tried ``ATTEMPTS`` times with a growing pause: the Hub connection drops now and then."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except Exception as error:
            if attempt == ATTEMPTS:
                raise RuntimeError(f"{what}: failed {ATTEMPTS} times, last with {error!r}") from error
            print(f"{what}: attempt {attempt} failed ({error!r}), trying again", flush=True)
            time.sleep(10 * attempt)


def run_domain(counter: ResolvedCounter, docs: Iterable[str], kind: str, lexer: str | None = None) -> dict:
    """One fertility row: this tokenizer over these documents, with units of ``kind``."""
    return {"tokenizer": counter.name, "revision": counter.revision, "unit": kind, "lexer": lexer or "",
            **fertility(counter, docs, kind, lexer=lexer), "tag": "measured"}


def pool(rows: list[dict]) -> dict:
    """One row for several parts of a domain: total tokens over total units, never a mean of the ratios."""
    total = {key: sum(row[key] for row in rows) for key in TOTALS}
    return {**rows[0], **total, "lexer": "per language", "fertility": total["tokens"] / total["units"],
            "tokens_per_char": total["tokens"] / total["chars"]}


def add_code_candidates(pools: dict[str, list[dict]], seen: set, rows: Iterable[dict], licences: set[str]) -> None:
    """Add to ``pools`` the files in a wanted language, under a permissive licence, not blank, not markup and not
    seen before.
    """
    for row in rows:
        language, code = row["language"], row["code"]
        if language not in pools or row["license"] not in licences or not code or not code.strip():
            continue
        if code.lstrip("\ufeff \t\r\n").startswith(MARKUP_STARTS):
            continue
        digest = hashlib.sha256(code.encode()).digest()
        if digest not in seen:
            seen.add(digest)
            pools[language].append(row)


def strip_comments(text: str, lexer: str) -> str:
    """``text`` without its comments and doc strings. C and C++ preprocessor lines, which pygments also files
    under comments, are kept.
    """
    kept = []
    for kind, value in get_lexer_by_name(lexer, stripnl=False, ensurenl=False).get_tokens(text):
        if not _is_comment(kind):
            kept.append(value)
        elif "\n" in value:
            kept.append("\n")  # a line comment can carry its newline
    return "".join(kept)


def _is_comment(kind) -> bool:
    if kind in Comment.Preproc or kind in Comment.PreprocFile:
        return False
    return kind in Comment or kind in String.Doc


def comment_share(texts: Iterable[str], lexer: str) -> float:
    """The share of non-space characters that sit in comments or doc strings."""
    comment = total = 0
    lex = get_lexer_by_name(lexer)
    for text in texts:
        for kind, value in lex.get_tokens(unicodedata.normalize("NFC", text)):
            size = len("".join(value.split()))
            total += size
            comment += size if _is_comment(kind) else 0
    return comment / total if total else 0.0


def join_fields(rows: Iterable[dict], fields: list[str], separator: str) -> list[str]:
    """One document per row: the named fields, joined."""
    return [separator.join(row[field] for field in fields) for row in rows]


def check_reference(rows: list[dict], reference: dict) -> list[tuple]:
    """(tokenizer, eval set, ours, published) for every published tokens/char we miss or did not measure."""
    ours = {(r["tokenizer"], r["part"]): r["tokens_per_char"] for r in rows if r["domain"] == "eval"}
    problems = []
    for name, values in reference.items():
        for part, published in values.items():
            value = ours.get((name, part))
            if value is None or abs(value - published) > TOLERANCE:
                problems.append((name, part, value, published))
    return problems


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _cached(parquet: Path, expected: dict) -> dict | None:
    """The manifest of ``parquet``, if the file is there, matches its hash and was made with ``expected``."""
    manifest = parquet.with_suffix(".manifest.json")
    if not parquet.exists() or not manifest.exists():
        return None
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if any(record.get(key) != value for key, value in expected.items()) or record["sha256"] != _sha256(parquet):
        return None
    return record


def _save(parquet: Path, table: pa.Table, record: dict) -> None:
    """Write a table and its manifest, the parquet last, so it never exists without the manifest."""
    parquet.parent.mkdir(parents=True, exist_ok=True)
    part = parquet.with_name(parquet.name + ".tmp")
    pq.write_table(table, part)
    record = {**record, "rows": table.num_rows, "sha256": _sha256(part),
              "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    parquet.with_suffix(".manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    part.replace(parquet)


def _documents(texts: list[str], source_id: str) -> pa.Table:
    ids = [hashlib.sha256(f"{source_id}\x00{text}".encode()).hexdigest()[:16] for text in texts]
    columns = {"doc_id": ids, "text": texts, "source_id": [source_id] * len(texts), "lang": [None] * len(texts)}
    return pa.table(columns, schema=SCHEMA)


def _row_group(repo: str, revision: str, file: str, seed: int) -> list[dict]:
    """The rows of one row group, picked by ``seed``, of one parquet file of the repo."""
    with HfFileSystem().open(f"datasets/{repo}@{revision}/{file}", "rb") as handle:
        parquet = pq.ParquetFile(handle, pre_buffer=False, buffer_size=1 << 20)
        group = random.Random(f"{seed}:{file}").randrange(parquet.num_row_groups)
        return parquet.read_row_group(group, columns=list(CODE_COLUMNS), use_threads=False).to_pylist()


def fetch_code(cfg: dict, out_dir: Path, seed: int) -> dict[str, tuple[list[str], dict]]:
    """``docs_per_language`` files for each language: {key: (texts, manifest)}.

    One row group is read from each of a seeded order of the repo's files, until every language has enough
    permissively licensed files; then the files are drawn at random from those candidates.
    """
    wanted, licences = cfg["docs_per_language"], set(cfg["licences_kept"])
    expected = {"hf_id": cfg["hf_id"], "revision": cfg["revision"], "seed": seed, "docs_wanted": wanted,
                "licences_kept": sorted(licences), "markup_skipped": list(MARKUP_STARTS)}
    paths = {key: out_dir / f"code.{key}.parquet" for key in cfg["languages"]}
    records = {key: _cached(path, expected) for key, path in paths.items()}
    if not all(records.values()):
        files = with_retries(lambda: HfApi().list_repo_files(cfg["hf_id"], repo_type="dataset",
                                                             revision=cfg["revision"]), cfg["hf_id"])
        files = sorted(f for f in files if f.endswith(".parquet"))
        random.Random(seed).shuffle(files)
        pools = {lang["name"]: [] for lang in cfg["languages"].values()}
        seen, read = set(), []
        for file in files[: cfg["max_row_groups"]]:
            rows = with_retries(lambda file=file: _row_group(cfg["hf_id"], cfg["revision"], file, seed), file)
            add_code_candidates(pools, seen, rows, licences)
            read.append(file)
            print(f"code: {len(read)} row groups, fewest candidates {min(map(len, pools.values()))}", flush=True)
            if all(len(p) >= wanted for p in pools.values()):
                break
        for key, lang in cfg["languages"].items():
            candidates = pools[lang["name"]]
            chosen = random.Random(f"{seed}:{key}").sample(candidates, min(wanted, len(candidates)))
            texts = [unicodedata.normalize("NFC", row["code"]) for row in chosen]
            used = {row["license"] for row in chosen}
            record = {
                **expected, "source_id": cfg["id"], "language": lang["name"], "candidates": len(candidates),
                "repos": len({row["repo_name"] for row in chosen}),
                "licence_counts": {name: sum(r["license"] == name for r in chosen) for name in sorted(used)},
                "chars": sum(map(len, texts)), "comment_char_share": round(comment_share(texts, lang["lexer"]), 4),
                "row_groups_read": len(read), "files": read,
            }
            _save(paths[key], _documents(texts, cfg["id"]), record)
    return {key: (read_sample(path).column("text").to_pylist(),
                  json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8")))
            for key, path in paths.items()}


def _source(cfg: dict) -> Source:
    """A registry ``Source`` for a domain of sources.yaml (they need not be in the atlas)."""
    sample = {"config": cfg["config"], "split": cfg["split"], "text_field": cfg["field"],
              "revision": cfg["revision"]}
    if "data_files" in cfg:
        sample["data_files"] = cfg["data_files"]
    fields = {f.name: cfg.get(f.name) for f in dataclasses.fields(Source)}
    return Source(**{**fields, "stages": (), "languages": ("en",), "status": "green", "sample": sample})


def fetch_stream(cfg: dict, out_dir: Path, seed: int) -> tuple[list[str], dict]:
    """``docs`` documents of a streamed source, through the Task 5 sampler."""
    parquet = out_dir / f"{cfg['id']}.parquet"
    expected = {"hf_id": cfg["hf_id"], "revision": cfg["revision"], "seed": seed, "max_docs": cfg["docs"]}
    if _cached(parquet, expected) is None:
        with_retries(lambda: sample_source(_source(cfg), out_dir, seed=seed, max_docs=cfg["docs"]), cfg["hf_id"])
    record = json.loads(parquet.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    return read_sample(parquet).column("text").to_pylist(), record


def fetch_agentic(cfg: dict, out_dir: Path, seed: int) -> dict[str, tuple[list[str], dict]]:
    """A uniform random draw of ``docs`` rows, once per part (the query, and the tools with the answers)."""
    expected = {"hf_id": cfg["hf_id"], "revision": cfg["revision"], "seed": seed, "docs_wanted": cfg["docs"]}
    paths = {part: out_dir / f"{cfg['id']}.{part}.parquet" for part in cfg["parts"]}
    if not all(_cached(path, expected) for path in paths.values()):
        file = with_retries(lambda: hf_hub_download(cfg["hf_id"], cfg["file"], repo_type="dataset",
                                                    revision=cfg["revision"]), cfg["hf_id"])
        rows = json.loads(Path(file).read_text(encoding="utf-8"))
        chosen = random.Random(seed).sample(rows, cfg["docs"])
        for part, spec in cfg["parts"].items():
            texts = [unicodedata.normalize("NFC", t) for t in join_fields(chosen, spec["fields"], "\n")]
            record = {**expected, "source_id": cfg["id"], "files": [cfg["file"]], "part": part,
                      "fields": spec["fields"], "rows_in_source": len(rows), "chars": sum(map(len, texts))}
            _save(paths[part], _documents(texts, cfg["id"]), record)
    return {part: (read_sample(path).column("text").to_pylist(),
                   json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8")))
            for part, path in paths.items()}


def load_eval(cfg: dict) -> tuple[list[str], dict]:
    """An evaluation set, held in memory only, with a record of which file it came from."""
    file = Path(with_retries(lambda: hf_hub_download(cfg["hf_id"], cfg["file"], repo_type="dataset",
                                                     revision=cfg["revision"]), cfg["hf_id"]))
    rows = pq.read_table(file, columns=cfg["fields"]).to_pylist()
    texts = [text for text in join_fields(rows, cfg["fields"], cfg.get("join", "")) if text]
    record = {"hf_id": cfg["hf_id"], "revision": cfg["revision"], "files": [cfg["file"]], "fields": cfg["fields"],
              "rows": len(texts), "chars": sum(map(len, texts)), "file_sha256": _sha256(file),
              "use": "measurement only, evaluation set"}
    return texts, record


def measure(sets: list[tuple], counters: list[ResolvedCounter]) -> list[dict]:
    """Rows for every (domain, part, texts, unit, lexer) set and tokenizer, plus the pooled code rows.

    A set with no unit is an evaluation set: its row keeps tokens per character and leaves the units empty.
    """
    rows = []
    for counter in counters:
        for domain, part, texts, unit, lexer in sets:
            row = {"domain": domain, "part": part, **run_domain(counter, texts, unit or "word", lexer)}
            if not unit:
                row.update(unit="", units="", fertility="")
            rows.append(row)
        for domain in ("code", "code-no-comments"):
            parts = [r for r in rows if r["domain"] == domain and r["tokenizer"] == counter.name]
            if parts:
                rows.append({**pool(parts), "domain": domain, "part": "all"})
        print(f"measured {counter.name} @ {counter.revision}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-reference", action="store_true", help="fail if a published row does not reproduce")
    parser.add_argument("--exp", type=Path, default=Path("experiments/E3"), help="experiment folder")
    parser.add_argument("--data", type=Path, default=Path("data/E3"), help="where samples are kept")
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((args.exp / "sources.yaml").read_text(encoding="utf-8"))
    seed, records, sets = cfg["seed"], {}, []

    code = cfg["code"]
    for key, (texts, record) in fetch_code(code, args.data, seed).items():
        lexer = code["languages"][key]["lexer"]
        records[f"code.{key}"] = record
        sets.append(("code", key, texts, code["unit"], lexer))
        sets.append(("code-no-comments", key, [strip_comments(t, lexer) for t in texts], code["unit"], lexer))
    for domain in ("math", "science"):
        texts, record = fetch_stream(cfg[domain], args.data, seed)
        records[cfg[domain]["id"]] = record
        sets.append((domain, cfg[domain]["id"], texts, cfg[domain]["unit"], None))
    agentic = cfg["agentic"]
    for part, (texts, record) in fetch_agentic(agentic, args.data, seed).items():
        records[f"{agentic['id']}.{part}"] = record
        sets.append(("agentic", part, texts, agentic["parts"][part]["unit"], None))
    for name, spec in cfg["eval"].items():
        texts, records[f"eval.{name}"] = load_eval(spec)
        sets.append(("eval", name, texts, None, None))

    manifests = args.exp / "results/manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for name, record in records.items():
        (manifests / f"{name}.manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    rows = measure(sets, [load_counter(name) for name in TOKENIZERS])
    if args.check_reference:
        reference = json.loads((args.exp / "reference.json").read_text(encoding="utf-8"))["values"]
        problems = check_reference(rows, reference)
        total = sum(len(v) for v in reference.values())
        if problems:
            for name, part, value, published in problems:
                print(f"MISS {name} {part}: ours {value}, published {published}", file=sys.stderr)
            print(f"reference check FAILED: {len(problems)} of {total} values differ", file=sys.stderr)
            return 1
        print(f"reference check passed: {total} of {total} values within {TOLERANCE}")

    table = args.exp / "results/domain_fertility.csv"
    write_csv(table, rows)
    for path in domain_fertility.draw(table, args.figures):
        print(f"wrote {path}")
    print(f"wrote {table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

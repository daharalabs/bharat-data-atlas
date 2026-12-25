"""E1: sample every green or amber source that has a ``sample`` block, and audit each (source, language) sample.

``python -m bda.audit.run``

Each pair is sampled and audited in its own process, with a time limit and retries, so one stalled download cannot stop
the rest. A finished pair is kept under ``--work`` and is not redone, so an interrupted run resumes. Samples stay under
``--work`` (git-ignored); ``audits.json`` and the sample manifests go to ``--results``. No document text and no matched
personal identifier is written to either.
"""

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from bda.atlas.registry import Source, hub_sample, load_registry, templated, validate
from bda.audit import AUDIT_VERSION
from bda.audit.contam import NgramIndex, missing_sets
from bda.audit.dup import exact_dup_rate, near_dup_flags
from bda.audit.pii import pii_hits
from bda.audit.script import script_counts
from bda.audit.tables import render, write_notes
from bda.audit.text import words
from bda.audit.translationese import WINDOW, translationese_signals
from bda.fetch.sample import read_sample, sample_source

# the plan's language set, in the plan's order
PLAN_LANGS = ("hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as", "en")
SCRIPT_OF = {
    "hi": "Devanagari", "mr": "Devanagari", "bn": "Bengali", "as": "Bengali", "te": "Telugu", "ta": "Tamil",
    "gu": "Gujarati", "ur": "Arabic", "kn": "Kannada", "or": "Oriya", "ml": "Malayalam", "pa": "Gurmukhi",
    "en": "Latin",
}
MAX_CHARS = 20_000_000
# samples of plain-text files drawn before manifests named their reader
OLD_TEXT_READER = "datasets text loader (older reader)"
# rows held for shuffling, lowered where one row is tens of kilobytes or more
SHUFFLE_BUFFERS = {"sansad-debates": 1_000, "opencodereasoning-2": 1_000, "kanoongpt-legal-documents": 1_000}
# sampled first, so that a run cut short has them
PRIORITY = ("fineweb-2", "sangraha-verified", "indiccorp-v2", "wikipedia", "sansad-debates")


def plan_pairs(src: Source) -> list[str | None]:
    """The languages to sample one by one, or ``[None]`` for one sample of the source's split."""
    mappings = [src.sample[k] for k in ("lang_configs", "lang_splits", "lang_values") if k in src.sample]
    if not mappings and not src.sample.get("lang_field") and not templated(src.sample.get("data_files")):
        return [None]
    return [lang for lang in PLAN_LANGS if lang in src.languages and all(lang in m for m in mappings)]


def audit_sample(path: Path, src: Source, benchmarks: NgramIndex) -> dict:
    """Measure one sample. ``path`` is the sample's parquet file, with its manifest beside it."""
    path = Path(path)
    manifest = json.loads(path.with_name(path.name.removesuffix(".parquet") + ".manifest.json").read_text("utf-8"))
    table = read_sample(path)
    texts = table.column("text").to_pylist()
    lang = table.column("lang")[0].as_py() if texts else None
    if lang is None and src.languages == ("en",):
        lang = "en"
    expected = SCRIPT_OF.get(lang)
    docs, chars = len(texts), sum(map(len, texts))

    scripts, pii, bench = Counter(), Counter(), Counter()
    hits = hit_docs = 0
    contaminated, window, window_words = [], [], 0
    for text in texts:
        scripts.update(script_counts(text))
        pii.update(pii_hits(text))
        found = benchmarks.matched(text)
        contaminated.append(bool(found))
        if found:
            hits += benchmarks.hits(text)
            hit_docs += 1
            bench.update(found)
        if window_words < WINDOW:
            window.append(text)
            window_words += len(words(text))
    flags = near_dup_flags(texts)
    signals = translationese_signals("\n".join(window), max_words=WINDOW)
    total = sum(scripts.values())
    types = ("aadhaar", "pan", "mobile", "email")

    audit = {
        "lang": lang, "docs": docs, "chars": chars, "mean_doc_chars": round(chars / docs) if docs else 0,
        "expected_script": expected,
        "script_purity": scripts[expected] / total if expected and total else None,
        "top_scripts": {name: round(n / total, 4) for name, n in scripts.most_common(3)} if total else {},
        "exact_dup_rate": exact_dup_rate(texts),
        "near_dup_rate": sum(flags) / docs if docs else 0.0,
        "pii_per_1k_docs": {t: 1e3 * pii[t] / docs if docs else 0.0 for t in types},
        "pii_per_1m_chars": {t: 1e6 * pii[t] / chars if chars else 0.0 for t in types},
        "bench_hits_per_1m_docs": 1e6 * hits / docs if docs else 0.0,
        "bench_docs_per_1m_docs": 1e6 * hit_docs / docs if docs else 0.0,
        "benchmarks_hit": sorted(bench),
        "ttr": signals["ttr"], "unigram_entropy": signals["unigram_entropy"], "ttr_words": signals["words"],
        # characters left after near duplicates (exact ones included) and documents with a benchmark hit
        "clean_chars": sum(len(t) for t, dup, bad in zip(texts, flags, contaminated, strict=True) if not (dup or bad)),
        "manifest_sha256": manifest["sha256"], "revision": manifest["revision"],
        "sample_date": manifest["created_utc"][:10], "max_chars": manifest["max_chars"], "audit_version": AUDIT_VERSION,
    }
    if "reader" in manifest:
        audit["reader"] = manifest["reader"]
    if benchmarks.not_indexed:
        audit["benchmarks_not_indexed"] = [f"{n}: not indexed: {why}" for n, why in benchmarks.not_indexed.items()]
    return audit


def _stem(src_id: str, lang: str | None) -> str:
    return src_id if lang is None else f"{src_id}.{lang}"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _same_settings(path: Path, src: Source, max_chars: int) -> bool:
    """Whether a manifest or a result records this cap and, if the registry pins one, this revision."""
    record = json.loads(path.read_text(encoding="utf-8"))
    pinned = src.sample.get("revision")
    return record.get("max_chars") == max_chars and (pinned is None or record.get("revision") == pinned)


def _same_buffer(manifest: Path, src: Source) -> bool:
    """Whether a sample was shuffled with at least the buffer its sample block asks for."""
    needed = src.sample.get("shuffle_buffer")
    return needed is None or json.loads(manifest.read_text(encoding="utf-8")).get("shuffle_buffer", 0) >= needed


def _is_current(done: Path, src: Source, max_chars: int, *, index_complete: bool) -> bool:
    """Whether a finished result can stand: same sample settings and definitions of the measures, and not audited
    against a benchmark index that lacked a set the index now has."""
    record = json.loads(done.read_text(encoding="utf-8"))
    if index_complete and record.get("benchmarks_not_indexed"):
        return False
    return record.get("audit_version") == AUDIT_VERSION and _same_settings(done, src, max_chars)


def _index_complete(index: Path) -> bool:
    return index.exists() and not missing_sets(NgramIndex.load(index))


def run_one(src: Source, lang: str | None, args: argparse.Namespace) -> int:
    """Sample (unless a sample of the same settings is there) and audit one pair."""
    stem = _stem(src.id, lang)
    samples = args.work / "samples"
    parquet, manifest = samples / f"{stem}.parquet", samples / f"{stem}.manifest.json"
    buffer = src.sample.get("shuffle_buffer") or SHUFFLE_BUFFERS.get(src.id)
    started = time.monotonic()
    try:
        if not (parquet.exists() and manifest.exists() and _same_settings(manifest, src, args.max_chars)
                and _same_buffer(manifest, src)):
            sample_source(src, samples, lang=lang, max_chars=args.max_chars, shuffle_buffer=buffer)
        sampled = time.monotonic()
        audit = audit_sample(parquet, src, NgramIndex.load(args.index))
    except Exception as error:
        cause = error.__cause__
        reason = f"sampling failed ({type(cause).__name__})" if cause else f"{type(error).__name__}"
        if isinstance(error, RuntimeError) and "no documents sampled" in str(error):
            reason = "no documents for this language in the split"
        _write_json(args.work / "failed" / f"{stem}.json", {"not sampled": reason})
        raise
    _write_json(args.work / "audit" / f"{stem}.json", audit)
    print(f"{stem}: {audit['docs']} docs, {audit['chars']} chars, sample {sampled - started:.0f} s, "
          f"audit {time.monotonic() - sampled:.0f} s")
    return 0


def _spawn(src: Source, lang: str | None, args: argparse.Namespace, deadline: float) -> None:
    stem = _stem(src.id, lang)
    done, failed = args.work / "audit" / f"{stem}.json", args.work / "failed" / f"{stem}.json"
    if done.exists() and _is_current(done, src, args.max_chars, index_complete=args.index_complete):
        return
    log = args.work / "logs" / f"{stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "bda.audit.run", "--one", src.id, "--lang", lang or "-",
               "--registry", str(args.registry), "--work", str(args.work), "--index", str(args.index),
               "--max-chars", str(args.max_chars)]
    for attempt in range(1, args.attempts + 1):
        if time.monotonic() > deadline:
            return
        if attempt == 1 and done.exists():  # stale: set it aside, so that only a new result counts as done
            done.replace(done.with_name(f"{stem}.stale.json"))
        print(f"[{datetime.now():%H:%M:%S}] start {stem} (attempt {attempt})", flush=True)
        with log.open("a", encoding="utf-8") as handle:
            try:
                code = subprocess.run(command, stdout=handle, stderr=handle, timeout=args.timeout, check=False).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        if done.exists():  # a process that hangs after writing its result still counts
            failed.unlink(missing_ok=True)
            print(f"[{datetime.now():%H:%M:%S}] done {stem}", flush=True)
            return
        print(f"[{datetime.now():%H:%M:%S}] failed {stem}: {code}", flush=True)
        if code == "timeout":
            _write_json(failed, {"not sampled": f"timed out after {args.timeout // 60} minutes"})
        elif failed.exists() and "no documents for this language" in failed.read_text():
            return
        time.sleep(20 * attempt)


def _entry(done: Path, manifest_path: Path) -> dict:
    """A finished result as it goes into ``audits.json``."""
    audit = json.loads(done.read_text(encoding="utf-8"))
    audit.pop("lang")
    if audit.pop("expected_script") is None:
        audit.pop("script_purity", None)
    else:
        audit.pop("top_scripts", None)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if "max_chars" in manifest:
        audit.setdefault("max_chars", manifest["max_chars"])
    reader = manifest.get("reader")
    if not reader and manifest.get("files") and all(f.endswith(".txt") for f in manifest["files"]):
        reader = OLD_TEXT_READER
    if reader:
        audit.setdefault("reader", reader)
    return audit


def collate(sources: Sequence[Source], args: argparse.Namespace) -> dict:
    """Merge what is under ``--work`` into ``audits.json`` and copy the manifests of new results.

    A measurement already in ``audits.json`` stays unless ``--work`` has a current result (``_is_current``) for that
    (source, language), so collating on a fresh clone, or after clearing ``data/``, loses nothing. Origin and status
    come from the registry whether or not the source is still sampled, so a licence downgrade reaches the results.
    """
    hardware = f"{_cpu()}, macOS" if sys.platform == "darwin" else platform.machine()
    manifests = args.results / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    previous_path = args.results / "audits.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    registry = {s.id: s for s in sources}
    planned = {s.id: s for s in sources if hub_sample(s) and s.status in ("green", "amber")}
    audits = {}
    for source_id in dict.fromkeys([*planned, *previous]):
        src, old = planned.get(source_id), previous.get(source_id)
        old_languages = old["languages"] if old else {}
        stems = {}
        if src:
            stems = {lang or ("en" if src.languages == ("en",) else "all"): _stem(src.id, lang) for lang in plan_pairs(src)}
        languages, new = {}, False
        for key in dict.fromkeys([*stems, *old_languages]):
            stem, kept = stems.get(key), old_languages.get(key)
            done = args.work / "audit" / f"{stem}.json"
            failed = args.work / "failed" / f"{stem}.json"
            measured_before = bool(kept) and "not sampled" not in kept
            usable = bool(stem) and done.exists() and (
                not measured_before or _is_current(done, src, args.max_chars, index_complete=args.index_complete)
            )
            if usable:
                manifest = args.work / "samples" / f"{stem}.manifest.json"
                languages[key] = _entry(done, manifest)
                new = True
                if manifest.exists():
                    shutil.copyfile(manifest, manifests / manifest.name)
            elif measured_before:
                languages[key] = kept
            elif stem and failed.exists():
                languages[key] = json.loads(failed.read_text(encoding="utf-8"))
            else:
                languages[key] = kept or {"not sampled": "pending: not reached in this run"}
        if old and not new:  # nothing measured here: the old line still says where the numbers came from
            setup = old["setup"]
        else:
            measured = [a for a in languages.values() if "not sampled" not in a]
            caps = sorted({a.get("max_chars", args.max_chars) for a in measured}) or [args.max_chars]
            dates = sorted({a["sample_date"] for a in measured})
            setup = (
                f"Setup: E1 audit (tag: measured). Data: at most {' or '.join(f'{c / 1e6:g}M' for c in caps)} "
                f"characters per language from `{src.hf_id}`, manifests in `experiments/E1/results/manifests/`. "
                f"Tokenizer: none. Hardware: {hardware}. Date: {', '.join(dates) or 'not sampled'}."
            )
        entry = registry.get(source_id)
        origin, status = (entry.origin, entry.status) if entry else (old["origin"], old["status"])
        audits[source_id] = {"setup": setup, "origin": origin, "status": status, "languages": languages}
    _write_json(args.results / "audits.json", audits)
    _write_summary(args.results / "summary.csv", audits)
    return audits


SUMMARY = (
    "docs", "chars", "mean_doc_chars", "script_purity", "exact_dup_rate", "near_dup_rate", "bench_docs_per_1m_docs",
    "bench_hits_per_1m_docs", "ttr", "ttr_words", "unigram_entropy", "clean_chars",
)


def _write_summary(path: Path, audits: dict) -> None:
    """One row per audited (source, language), the same numbers as ``audits.json`` in a flat table. ``audit_version``
    says which definitions a row was measured under; a result that records none is version 1 (``OLDER_DEFINITIONS``)."""
    types = ("aadhaar", "pan", "mobile", "email")
    header = ["source", "lang", "origin", "status", "tag", "audit_version", *SUMMARY,
              *(f"{t}_per_1k_docs" for t in types),
              *(f"{t}_per_1m_chars" for t in types), "benchmarks_hit"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for source, entry in audits.items():
            for lang, a in entry["languages"].items():
                if "not sampled" in a:
                    continue
                writer.writerow([source, lang, entry["origin"], entry["status"], "measured", a.get("audit_version", 1),
                                 *(a.get(k, "") for k in SUMMARY),
                                 *(a["pii_per_1k_docs"][t] for t in types),
                                 *(a["pii_per_1m_chars"][t] for t in types), "; ".join(a["benchmarks_hit"])])


def _cpu() -> str:
    done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
    return done.stdout.strip() or platform.machine()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, default=Path("atlas/sources.yaml"))
    parser.add_argument("--work", type=Path, default=Path("data/E1"))
    parser.add_argument("--results", type=Path, default=Path("experiments/E1/results"))
    parser.add_argument("--index", type=Path, default=Path("data/bench_index.pkl"))
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=2400, help="seconds per attempt")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--hours", type=float, default=6.0, help="start no new pair after this long")
    parser.add_argument("--only", nargs="*", help="source ids")
    parser.add_argument("--collate", action="store_true", help="only rewrite audits.json from what is under --work")
    parser.add_argument("--tables", action="store_true", help="only rewrite the tables in NOTES.md from audits.json")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--lang", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    sources = load_registry(args.registry)
    errors = validate(sources)
    if errors:
        print("\n".join(errors))
        return 1
    if args.one:
        src = next(s for s in sources if s.id == args.one)
        return run_one(src, None if args.lang == "-" else args.lang, args)
    if args.tables:
        audits = json.loads((args.results / "audits.json").read_text(encoding="utf-8"))
        notes = args.results.parent / "NOTES.md"
        write_notes(notes, render(audits, sources))
        print(f"rewrote the tables in {notes}")
        return 0
    args.index_complete = _index_complete(args.index)
    if not args.collate:
        if not args.index.exists():
            raise FileNotFoundError(f"{args.index}: build it first with python -m bda.audit.contam")
        picked = [s for s in sources if hub_sample(s) and s.status in ("green", "amber")
                  and (not args.only or s.id in args.only)]
        picked.sort(key=lambda s: PRIORITY.index(s.id) if s.id in PRIORITY else len(PRIORITY))
        pairs = [(src, lang) for src in picked for lang in plan_pairs(src)]
        deadline = time.monotonic() + args.hours * 3600
        print(f"{len(pairs)} (source, language) pairs, {datetime.now(UTC):%Y-%m-%d %H:%M} UTC", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda pair: _spawn(*pair, args, deadline), pairs))
    audits = collate(sources, args)
    rows = [a for source in audits.values() for a in source["languages"].values()]
    done = sum("not sampled" not in a for a in rows)
    print(f"{done} of {len(rows)} pairs audited, {len(audits)} sources -> {args.results / 'audits.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

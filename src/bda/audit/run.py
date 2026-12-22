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

from bda.atlas.registry import Source, load_registry, validate
from bda.audit.contam import NgramIndex
from bda.audit.dup import exact_dup_rate, near_dup_flags
from bda.audit.pii import pii_hits
from bda.audit.script import script_counts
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
# rows held for shuffling, lowered where one row is tens of kilobytes or more
SHUFFLE_BUFFERS = {"sansad-debates": 1_000, "opencodereasoning-2": 1_000, "kanoongpt-legal-documents": 1_000}
# sampled first, so that a run cut short has them
PRIORITY = ("fineweb-2", "sangraha-verified", "indiccorp-v2", "wikipedia", "sansad-debates")


def plan_pairs(src: Source) -> list[str | None]:
    """The languages to sample one by one, or ``[None]`` for one sample of the source's split."""
    mappings = [src.sample[k] for k in ("lang_configs", "lang_splits", "lang_values") if k in src.sample]
    if not mappings and not src.sample.get("lang_field"):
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
            window_words += len(text.split())
    flags = near_dup_flags(texts)
    signals = translationese_signals("\n".join(window))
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
        "sample_date": manifest["created_utc"][:10],
    }
    return audit


def _stem(src_id: str, lang: str | None) -> str:
    return src_id if lang is None else f"{src_id}.{lang}"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _same_settings(manifest: Path, src: Source, max_chars: int) -> bool:
    """Whether the sample on disk was drawn with this cap and, if the registry pins one, this revision."""
    record = json.loads(manifest.read_text(encoding="utf-8"))
    pinned = src.sample.get("revision")
    return record["max_chars"] == max_chars and (pinned is None or record["revision"] == pinned)


def run_one(src: Source, lang: str | None, args: argparse.Namespace) -> int:
    """Sample (unless a sample of the same settings is there) and audit one pair."""
    stem = _stem(src.id, lang)
    samples = args.work / "samples"
    parquet, manifest = samples / f"{stem}.parquet", samples / f"{stem}.manifest.json"
    buffer = SHUFFLE_BUFFERS.get(src.id)
    started = time.monotonic()
    try:
        if not (parquet.exists() and manifest.exists() and _same_settings(manifest, src, args.max_chars)):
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
    if done.exists():
        return
    log = args.work / "logs" / f"{stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "bda.audit.run", "--one", src.id, "--lang", lang or "-",
               "--registry", str(args.registry), "--work", str(args.work), "--index", str(args.index),
               "--max-chars", str(args.max_chars)]
    for attempt in range(1, args.attempts + 1):
        if time.monotonic() > deadline:
            return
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


def collate(sources: Sequence[Source], args: argparse.Namespace) -> dict:
    """Write ``audits.json`` and copy the manifests from what is under ``--work``."""
    hardware = f"{_cpu()}, macOS" if sys.platform == "darwin" else platform.machine()
    manifests = args.results / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    audits = {}
    for src in sources:
        if src.sample is None or src.status not in ("green", "amber"):
            continue
        languages, dates = {}, set()
        for lang in plan_pairs(src):
            stem = _stem(src.id, lang)
            done, failed = args.work / "audit" / f"{stem}.json", args.work / "failed" / f"{stem}.json"
            key = lang or ("en" if src.languages == ("en",) else "all")
            if done.exists():
                audit = json.loads(done.read_text(encoding="utf-8"))
                audit.pop("lang")
                if audit.pop("expected_script") is None:
                    audit.pop("script_purity")
                else:
                    audit.pop("top_scripts")
                dates.add(audit["sample_date"])
                languages[key] = audit
                shutil.copyfile(args.work / "samples" / f"{stem}.manifest.json", manifests / f"{stem}.manifest.json")
            elif failed.exists():
                languages[key] = json.loads(failed.read_text(encoding="utf-8"))
            else:
                languages[key] = {"not sampled": "pending: not reached in this run"}
        setup = (
            f"Setup: E1 audit (tag: measured). Data: at most {args.max_chars / 1e6:g}M characters per language from "
            f"`{src.hf_id}`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: {hardware}. "
            f"Date: {', '.join(sorted(dates)) or 'not sampled'}."
        )
        audits[src.id] = {"setup": setup, "origin": src.origin, "status": src.status, "languages": languages}
    _write_json(args.results / "audits.json", audits)
    _write_summary(args.results / "summary.csv", audits)
    return audits


SUMMARY = (
    "docs", "chars", "mean_doc_chars", "script_purity", "exact_dup_rate", "near_dup_rate", "bench_docs_per_1m_docs",
    "bench_hits_per_1m_docs", "ttr", "ttr_words", "unigram_entropy", "clean_chars",
)


def _write_summary(path: Path, audits: dict) -> None:
    """One row per audited (source, language), the same numbers as ``audits.json`` in a flat table."""
    types = ("aadhaar", "pan", "mobile", "email")
    header = ["source", "lang", "origin", "status", *SUMMARY, *(f"{t}_per_1k_docs" for t in types),
              *(f"{t}_per_1m_chars" for t in types), "benchmarks_hit"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for source, entry in audits.items():
            for lang, a in entry["languages"].items():
                if "not sampled" in a:
                    continue
                writer.writerow([source, lang, entry["origin"], entry["status"], *(a.get(k, "") for k in SUMMARY),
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
    if not args.collate:
        if not args.index.exists():
            raise FileNotFoundError(f"{args.index}: build it first with python -m bda.audit.contam")
        picked = [s for s in sources if s.sample and s.status in ("green", "amber")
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

"""The generated tables of ``experiments/E1/NOTES.md``, from ``audits.json`` and the registry.

``python -m bda.audit.run --tables``

Rates are pooled over a source's audited languages, weighted by documents (by characters for script purity and the
per-character rates). Only the block between the two markers in the notes is rewritten.
"""

from collections.abc import Sequence
from pathlib import Path

from bda.atlas.registry import Source, hub_sample
from bda.audit import OLDER_DEFINITIONS, older_definitions

BEGIN = "<!-- tables:begin (python -m bda.audit.run --tables) -->"
END = "<!-- tables:end -->"
TYPES = ("aadhaar", "pan", "mobile", "email")
TRANSLATED = "sangraha-synthetic"
HUMAN = ("sangraha-verified", "fineweb-2", "indiccorp-v2", "wikipedia")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _pooled(entries: list[dict], value, weight: str) -> float | None:
    pairs = [(value(a), a[weight]) for a in entries if value(a) is not None]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total else None


def _number(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _rate(measure: str, kind: str):
    return lambda audit: audit[measure][kind]


def _source_tables(audits: dict, measured: dict) -> list[str]:
    quality, pii, older, outdated = [], [], [], []
    for source, entries in sorted(measured.items()):
        name = source
        drawn = [lang for lang, a in audits[source]["languages"].items() if "older reader" in a.get("reader", "")]
        if drawn:
            name = f"{source} †"
            older.append(f"{source} ({', '.join(drawn)})")
        langs = [lang for lang, a in audits[source]["languages"].items() if older_definitions(a)]
        if langs:
            name = f"{name} ‡"
            outdated.append(f"{source} ({', '.join(langs)})")
        purity = _pooled(entries, lambda a: a.get("script_purity"), "chars")
        quality.append([
            name, str(len(entries)), f"{sum(a['docs'] for a in entries):,}",
            f"{sum(a['chars'] for a in entries) / 1e6:.1f}", _number(None if purity is None else 100 * purity, ".1f"),
            _number(100 * _pooled(entries, lambda a: a["exact_dup_rate"], "docs"), ".2f"),
            _number(100 * _pooled(entries, lambda a: a["near_dup_rate"], "docs"), ".2f"),
            _number(_pooled(entries, lambda a: a["bench_hits_per_1m_docs"], "docs"), ".0f"),
            _number(_pooled(entries, lambda a: a["bench_docs_per_1m_docs"], "docs"), ".0f"),
            ", ".join(sorted({n for a in entries for n in a["benchmarks_hit"]})) or "none",
        ])
        row = [name]
        row += [_number(_pooled(entries, _rate("pii_per_1k_docs", t), "docs"), ".3f") for t in TYPES]
        row += [_number(_pooled(entries, _rate("pii_per_1m_chars", t), "chars"), ".2f") for t in ("mobile", "email")]
        pii.append(row)
    blocks = [
        "### Script, duplicates and benchmark overlap",
        _table(["Source", "Langs", "Docs", "M chars", "Script purity %", "Exact dup %", "Near dup %",
                "Bench hits /1M docs", "Bench-hit docs /1M docs", "Benchmarks hit"], quality),
        "### PII pattern counts",
        _table(["Source", "Aadhaar /1k docs", "PAN /1k docs", "Mobile /1k docs", "Email /1k docs", "Mobile /1M chars",
                "Email /1M chars"], pii),
    ]
    if older:
        blocks.append(
            f"† Sampled with the older reader (`datasets`' text loader): {', '.join(older)}. The sampler now decodes text "
            "files itself, so a new sample may hold different documents."
        )
    if outdated:
        blocks.append(
            f"‡ Older definitions, so not comparable with unmarked rows on these measures: {OLDER_DEFINITIONS}. A row "
            f"pools all its languages; these are the older ones: {'; '.join(outdated)}."
        )
    missing = sorted({m for entries in measured.values() for a in entries for m in a.get("benchmarks_not_indexed", [])})
    if missing:
        blocks.append(f"Benchmarks missing from the index of some pairs: {'; '.join(missing)}.")
    return blocks


def _translationese(audits: dict) -> list[str]:
    rows, lower_ttr, lower_entropy = [], 0, 0
    for lang, translated in audits.get(TRANSLATED, {}).get("languages", {}).items():
        if "not sampled" in translated:
            continue
        human = [audits.get(s, {}).get("languages", {}).get(lang) for s in HUMAN]
        # a ratio from a much shorter window is not comparable
        human = [a for a in human
                 if a and "not sampled" not in a and a["ttr_words"] >= 0.9 * translated["ttr_words"]]
        if not human:
            continue
        ttr, entropy = [a["ttr"] for a in human], [a["unigram_entropy"] for a in human]
        lower_ttr += translated["ttr"] < min(ttr)
        lower_entropy += translated["unigram_entropy"] < min(entropy)
        mark = " ‡" if any(map(older_definitions, [translated, *human])) else ""
        rows.append([
            f"{lang}{mark}", f"{translated['ttr']:.3f}", f"{min(ttr):.3f}-{max(ttr):.3f} ({len(human)})",
            f"{translated['unigram_entropy']:.2f}", f"{min(entropy):.2f}-{max(entropy):.2f}",
        ])
    if not rows:
        return []
    header = ["Lang", "TTR translated", "TTR human, range (sources)", "Entropy translated", "Entropy human, range"]
    return [
        "### Translated against human text",
        (
            f"`{TRANSLATED}` against {', '.join(HUMAN)}. It is below every human source in type-token ratio in "
            f"{lower_ttr} of {len(rows)} languages, and in unigram entropy in {lower_entropy} of {len(rows)}."
        ),
        _table(header, rows),
    ]


def _why_no_sample(src: Source) -> str:
    if src.status == "red":
        return "red: not for training"
    if src.status == "hold":
        return "rights unverified"
    if hub_sample(src):
        return "has a sample block, not run yet"
    if src.sample is not None:
        return f"read by the {src.sample['fetch']} fetcher, not the audit sampler"
    if src.stages == ("EVAL",):
        return "evaluation only"
    if src.gated != "no":
        return "gated, no sample block"
    if src.hf_id is None:
        return "no Hugging Face repo"
    return "no sample block"


def render(audits: dict, sources: Sequence[Source]) -> str:
    """The Markdown that goes between the markers."""
    measured = {s: [a for a in e["languages"].values() if "not sampled" not in a] for s, e in audits.items()}
    measured = {s: entries for s, entries in measured.items() if entries}
    pairs = sum(len(e["languages"]) for e in audits.values())
    done = sum(len(entries) for entries in measured.values())
    chars = sum(a["chars"] for entries in measured.values() for a in entries)
    sampleable = sum(hub_sample(s) and s.status in ("green", "amber") for s in sources)
    blocks = [
        (
            f"**{done} of {pairs} (source, language) pairs audited, from {len(measured)} of {sampleable} sampleable "
            f"sources, {chars / 1e9:.2f}B characters.**"
        ),
        *_source_tables(audits, measured),
        *_translationese(audits),
    ]
    unfinished = {}
    for source, entry in audits.items():
        for lang, audit in entry["languages"].items():
            if "not sampled" in audit:
                unfinished.setdefault((audit["not sampled"], source), []).append(lang)
    if unfinished:
        order = sorted(unfinished, key=lambda k: (k[0].startswith("pending"), k[1]))
        rows = [[source, ", ".join(unfinished[reason, source]), reason] for reason, source in order]
        blocks += ["### Pairs not finished or failed", _table(["Source", "Languages", "Reason"], rows)]
    others = [s for s in sources if s.id not in audits]
    if others:
        rows = [[s.id, s.status, s.gated, _why_no_sample(s), s.reason] for s in
                sorted(others, key=lambda s: (s.status, s.id))]
        blocks += [
            "### Sources not sampled",
            "Status and reason are the registry's (`atlas/sources.yaml`).",
            _table(["Source", "Status", "Gated", "Why no sample", "Registry reason"], rows),
        ]
    return "\n\n".join(blocks)


def write_notes(path: Path, block: str) -> None:
    """Replace what is between the markers of the notes at ``path``."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        raise ValueError(f"{path}: the table markers are missing")
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    path.write_text(f"{head}{BEGIN}\n\n{block}\n\n{END}{tail}", encoding="utf-8")

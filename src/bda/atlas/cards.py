"""Render one Markdown card per source.

``python -m bda.atlas.cards --registry atlas/sources.yaml --out atlas/cards``

Measured audits come from ``--audits`` (by default ``experiments/E1/results/audits.json`` beside the registry's
``atlas/`` directory), so regenerating the cards keeps them.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from bda.atlas.registry import Source, load_registry, validate
from bda.audit import OLDER_DEFINITIONS, older_definitions


def _value(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_value(v)}" for k, v in value.items()) or "none"
    if isinstance(value, (list, tuple)):
        return ", ".join(_value(v) for v in value) or "none"
    return str(value)


def _table(header: tuple[str, str], rows: list[tuple[str, object]]) -> str:
    def cell(value: object) -> str:
        return _value(value).replace("|", "\\|").replace("\n", " ")

    lines = [f"| {header[0]} | {header[1]} |", "|---|---|"]
    lines += [f"| {cell(key)} | {cell(value)} |" for key, value in rows]
    return "\n".join(lines)


# written to the samples table, not to the measures table
_PROVENANCE = ("manifest_sha256", "revision", "sample_date", "max_chars", "reader", "audit_version")


def _rows_table(header: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return _value(value).replace("|", "\\|").replace("\n", " ")

    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    lines += [f"| {' | '.join(cell(v) for v in row)} |" for row in rows]
    return "\n".join(lines)


def _language_tables(languages: dict[str, dict]) -> str:
    """A measures table and a samples table, one row per language, and a line for each language not sampled."""
    measured = {lang: audit for lang, audit in languages.items() if "not sampled" not in audit}
    blocks = []
    if measured:
        columns = list(dict.fromkeys(k for audit in measured.values() for k in audit if k not in _PROVENANCE))
        blocks.append(_rows_table(["lang", *columns], [[lang, *(a.get(c) for c in columns)] for lang, a in measured.items()]))
        columns = [c for c in _PROVENANCE if any(c in audit for audit in measured.values())]
        if columns:
            rows = [[lang, *(a.get(c) for c in columns)] for lang, a in measured.items()]
            blocks.append(_rows_table(["lang", *columns], rows))
    outdated = [lang for lang, audit in measured.items() if older_definitions(audit)]
    if outdated:
        blocks.append(
            f"Older definitions ({', '.join(outdated)}): these values were measured before the current audit version. "
            f"{OLDER_DEFINITIONS}."
        )
    old = [lang for lang, audit in measured.items() if "older reader" in audit.get("reader", "")]
    if old:
        blocks.append(
            f"Sampled with an older text reader ({', '.join(old)}): the sampler now decodes text files itself, so a "
            "new sample may hold different documents."
        )
    blocks += [f"Not sampled, {lang}: {audit['not sampled']}" for lang, audit in languages.items() if lang not in measured]
    return "\n\n".join(blocks)


def render_card(source: Source, audit: dict | None) -> str:
    """Return the card as Markdown. An audit's ``setup`` key becomes the setup line above its table."""
    facts = _table(
        ("Field", "Value"),
        [
            ("Licence", source.licence),
            ("Gated", source.gated),
            ("Origin", source.origin),
            ("Stages", source.stages),
            ("Status", source.status),
            ("Course reference", source.course_ref or "none"),
            ("Languages", source.languages or "none listed"),
            ("Hugging Face id", source.hf_id or "none"),
            ("URL", source.url),
        ],
    )
    if audit is None:
        measured = "_not yet measured_"
    elif "languages" in audit:
        measured = _language_tables(audit["languages"])
        if "setup" in audit:
            measured = f"{audit['setup']}\n\n{measured}"
    else:
        rows = [(key, value) for key, value in audit.items() if key != "setup"]
        measured = _table(("Measure", "Value (measured)"), rows)
        if "setup" in audit:
            measured = f"{audit['setup']}\n\n{measured}"
    return f"# {source.name}\n\n{facts}\n\n## Why\n\n{source.reason}\n\n## Audit\n\n{measured}\n"


def write_cards(sources: Sequence[Source], audits: dict[str, dict], out_dir: Path) -> None:
    """Write ``<out_dir>/<id>.md`` for every source, with its audit if there is one."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for source in sources:
        card = render_card(source, audits.get(source.id))
        (out_dir / f"{source.id}.md").write_text(card, encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate source cards, with any measured audits.")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audits", type=Path, help="audits.json (default: experiments/E1/results/audits.json)")
    args = parser.parse_args(argv)
    sources = load_registry(args.registry)
    errors = validate(sources)
    if errors:
        print("\n".join(errors))
        return 1
    path = args.audits or args.registry.resolve().parents[1] / "experiments" / "E1" / "results" / "audits.json"
    if args.audits is None and not path.exists():
        audits = {}
    else:
        audits = json.loads(path.read_text(encoding="utf-8"))
    write_cards(sources, audits, args.out)
    print(f"wrote {len(sources)} cards to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

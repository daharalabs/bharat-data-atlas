"""Render one Markdown card per source.

``python -m bda.atlas.cards --registry atlas/sources.yaml --out atlas/cards``
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from bda.atlas.registry import Source, load_registry, validate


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
    parser = argparse.ArgumentParser(description="Generate source cards without audit results.")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sources = load_registry(args.registry)
    errors = validate(sources)
    if errors:
        print("\n".join(errors))
        return 1
    write_cards(sources, {}, args.out)
    print(f"wrote {len(sources)} cards to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

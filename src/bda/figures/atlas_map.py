"""E1 figure: audited sources by origin and status, with bars for the clean characters measured in each sample.

Reads ``audits.json`` only. Clean characters are what is left of the audited sample after near duplicates and documents
with a benchmark hit are removed. Each sample is capped, so a bar shows mostly how many languages were sampled and how
much of each survived, not how large the source is.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from bda.figures.fertility_parity import THEMES

ORIGINS = ("human", "ocr", "translated", "mixed", "synthetic")
# red and hold appear when a sampled source is downgraded after it was measured
STATUSES = ("green", "amber", "red", "hold")
STATUS_SERIES = {"green": 5, "amber": 3, "red": 7, "hold": 6}  # palette slots
WIDTH, LEFT, RIGHT, TOP, ROW, BAR, HEADER = 860, 240, 90, 84, 20, 12, 30  # pixels


def groups(audits: dict) -> dict[tuple[str, str], list[tuple[str, int, int]]]:
    """(origin, status) -> (source id, clean characters, languages sampled), largest first."""
    found = {}
    for source, audit in audits.items():
        sampled = [a for a in audit["languages"].values() if "clean_chars" in a]
        if sampled:
            row = (source, sum(a["clean_chars"] for a in sampled), len(sampled))
            found.setdefault((audit["origin"], audit["status"]), []).append(row)
    order = sorted(found, key=lambda k: (ORIGINS.index(k[0]), STATUSES.index(k[1])))
    return {key: sorted(found[key], key=lambda r: (-r[1], r[0])) for key in order}


def draw(audits_json: Path, out_dir: Path) -> list[Path]:
    """Write atlas_map_light.svg and atlas_map_dark.svg to ``out_dir`` and return their paths."""
    audits = json.loads(Path(audits_json).read_text(encoding="utf-8"))
    rows = groups(audits)
    missing = sorted(s for s, a in audits.items() if not any("clean_chars" in x for x in a["languages"].values()))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"atlas_map_{mode}.svg"
        _draw_one(path, theme, rows, missing)
        paths.append(path)
    return paths


def _draw_one(path: Path, theme: dict, rows: dict, missing: list[str]) -> None:
    body = sum(HEADER + ROW * len(values) for values in rows.values())
    height = TOP + body + (44 if missing else 16)
    largest = max((r[1] for values in rows.values() for r in values), default=1) or 1
    scale = (WIDTH - LEFT - RIGHT) / largest
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e1", "font.size": 11, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel; the axes are the whole canvas, in pixels from the top left
        fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=72, facecolor=theme["surface"])
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(height, 0)
        ax.axis("off")
        ax.text(16, 24, "Atlas map: audited sources by origin and status", fontsize=15, weight="bold")
        ax.text(16, 44, "Clean characters in the audited sample, capped per source and language. In brackets: languages"
                " sampled.", color=theme["muted"])
        ax.text(16, 60, "A bar is not the size of the source.", color=theme["muted"])
        y = TOP
        for (origin, status), values in rows.items():
            ax.text(16, y + 18, f"{origin}, {status}", weight="bold")
            ax.plot((16, WIDTH - 16), (y + 25, y + 25), color=theme["grid"], linewidth=1)
            y += HEADER
            for source, chars, languages in values:
                length = max(chars * scale, 2)
                ax.text(LEFT - 8, y + ROW / 2, f"{source} ({languages})", ha="right", va="center", fontsize=10,
                        color=theme["ink"])
                ax.add_patch(Rectangle((LEFT, y + (ROW - BAR) / 2), length, BAR,
                                       color=theme["series"][STATUS_SERIES[status]], linewidth=0))
                ax.text(LEFT + length + 6, y + ROW / 2, f"{chars / 1e6:.1f}M", va="center", fontsize=10,
                        color=theme["muted"])
                y += ROW
        if missing:
            ax.text(16, y + 28, f"Not sampled: {', '.join(missing)}", fontsize=10, color=theme["muted"])
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", type=Path, default=Path("experiments/E1/results/audits.json"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.audits, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

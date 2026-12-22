"""E4 figure: mean Indic fertility against vocabulary size, one line per alpha, with published tokenizers as points.

Reads ``sweep.csv`` and ``references.csv`` only; the chosen size is the row ``sweep.csv`` marks ``chosen``.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bda.figures.fertility_parity import THEMES

LABELS = {"gemma-4": "Gemma 4", "sarvam-30b": "Sarvam-30B", "o200k": "o200k", "brahmic-131k": "BrahmicTokenizer-131K"}
MARKERS = ("o", "s", "^")


def draw(sweep: Path, references: Path, out_dir: Path) -> list[Path]:
    """Write e4_knee_light.svg and e4_knee_dark.svg to ``out_dir`` and return their paths."""
    with Path(sweep).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with Path(references).open(encoding="utf-8") as handle:
        points = [(r["tokenizer"], int(r["vocab"]), float(r["mean_indic_fertility"])) for r in csv.DictReader(handle)]
    lines = {}
    for row in rows:
        lines.setdefault(row["alpha"], []).append((int(row["vocab"]), float(row["mean_indic_fertility"])))
    if len(lines) > len(MARKERS):
        raise ValueError(f"{len(lines)} alphas, but the figure has {len(MARKERS)} markers")
    chosen = next(((int(r["vocab"]), r["alpha"]) for r in rows if r["chosen"] == "1"), None)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e4_knee_{mode}.svg"
        _draw_one(path, theme, lines, points, chosen)
        paths.append(path)
    return paths


def _draw_one(path: Path, theme: dict, lines: dict, points: list, chosen: tuple | None) -> None:
    width, height, left, right, top, bottom = 860, 500, 56, 28, 100, 56
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e4", "font.size": 11, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])
        ax = fig.add_axes((left / width, bottom / height, (width - left - right) / width,
                           (height - top - bottom) / height))
        ax.set_facecolor(theme["surface"])
        handles = []
        for i, (alpha, values) in enumerate(sorted(lines.items())):
            x, y = zip(*sorted(values), strict=True)
            handles += ax.plot(x, y, color=theme["series"][i], marker=MARKERS[i], markersize=6, linewidth=2,
                               label=f"ours, alpha {alpha}", zorder=3)
        for name, vocab, value in points:
            ax.plot(vocab, value, marker="D", markersize=8, linestyle="none", color=theme["muted"], zorder=4)
            ax.annotate(f"{LABELS.get(name, name)} {value:.2f}", (vocab, value), xytext=(7, 5),
                        textcoords="offset points", fontsize=10, color=theme["ink"])
        if chosen:
            ax.axvline(chosen[0], color=theme["axis"], linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
            ax.annotate(f"chosen: {chosen[0]:,}, alpha {chosen[1]}", (chosen[0], 1), xycoords=("data", "axes fraction"),
                        xytext=(5, -12), textcoords="offset points", fontsize=10, color=theme["ink"])
        else:
            ax.annotate("No size in the sweep passes the decision rule, so none is marked.", (0, 0),
                        xycoords="axes fraction", xytext=(0, -44), textcoords="offset points", fontsize=10,
                        color=theme["muted"])
        sizes = sorted({vocab for values in lines.values() for vocab, _ in values})
        ax.set_xticks(sizes, [f"{v / 1024:.0f}K" for v in sizes])
        extent = sizes + [vocab for _, vocab, _ in points]
        ax.set_xlim(min(extent) * 0.85, max(extent) * 1.08)
        ax.set_xlabel("vocabulary size", color=theme["muted"])
        ax.tick_params(length=0, colors=theme["muted"])
        ax.grid(axis="y", color=theme["grid"], linewidth=1, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
        ax.spines["bottom"].set_color(theme["axis"])

        def at(y):  # pixels from the top -> figure fraction
            return 1 - y / height

        fig.text(16 / width, at(24), "Mean Indic fertility by vocabulary size", fontsize=15, weight="bold")
        fig.text(16 / width, at(44), "Tokens per word on FLORES-200, mean over 12 Indian languages. Lower is better.",
                 color=theme["muted"])
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(10 / width, at(56)), ncols=len(handles),
                   frameon=False, labelcolor=theme["ink"], borderaxespad=0)
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("experiments/E4/results/sweep.csv"))
    parser.add_argument("--references", type=Path, default=Path("experiments/E4/results/references.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.sweep, args.references, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

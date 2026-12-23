"""E4b figure: FLORES parity per language, E4's tokenizer against each budget setting, with E4's 1.25 line.

Reads ``settings_rows.csv`` only. A dot plot, since the settings differ by little: the axis need not start at zero.
The baseline and the control are grey (filled and hollow), the settings in three colours that stay apart for colour-blind
readers, and each series has its own marker and lane.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bda.figures.fertility_parity import NAMES, PARITY_LINE, THEMES

BASELINE, CONTROL = "E4", "S0"
LABELS = {BASELINE: "E4, one BPE", "S0": "S0, bucketed (control)", "S1": "S1, Arabic and Gurmukhi ×1.5",
          "S2": "S2, ×2", "S3": "S3, ×2 from Indic only"}
MARKERS = ("s", "^", "v")


def draw(rows_csv: Path, out_dir: Path) -> list[Path]:
    """Write e4b_parity_light.svg and e4b_parity_dark.svg to ``out_dir`` and return their paths."""
    with Path(rows_csv).open(encoding="utf-8") as handle:
        rows = {row["setting"]: row for row in csv.DictReader(handle)}
    settings = [name for name in rows if name not in (BASELINE, CONTROL)]
    if len(settings) > len(MARKERS):
        raise ValueError(f"{len(settings)} settings, but the figure has {len(MARKERS)} markers")
    langs = [key.removeprefix("parity_") for key in rows[BASELINE] if key.startswith("parity_")]
    langs.sort(key=lambda lang: -float(rows[BASELINE][f"parity_{lang}"]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e4b_parity_{mode}.svg"
        _draw_one(path, theme, rows, settings, langs)
        paths.append(path)
    return paths


def _draw_one(path: Path, theme: dict, rows: dict, settings: list[str], langs: list[str]) -> None:
    band, width, left, right, top, bottom = 40, 860, 96, 28, 120, 48
    height = top + band * len(langs) + bottom
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e4b", "font.size": 11, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])
        ax = fig.add_axes((left / width, bottom / height, (width - left - right) / width,
                           band * len(langs) / height))
        ax.set_facecolor(theme["surface"])
        # one lane per series inside each language's band, the baseline in the middle and in grey
        lanes = [name for name in (BASELINE, CONTROL) if name in rows] + settings
        step = 0.62 / max(len(lanes) - 1, 1)
        handles = []
        for i, name in enumerate(lanes):
            x = [float(rows[name][f"parity_{lang}"]) for lang in langs]
            y = [row - 0.31 + i * step for row in range(len(langs))]
            if name == BASELINE:
                look = {"marker": "D", "color": theme["muted"], "markeredgecolor": theme["surface"]}
            elif name == CONTROL:
                look = {"marker": "o", "markerfacecolor": "none", "markeredgecolor": theme["muted"],
                        "color": theme["muted"]}
            else:
                number = settings.index(name)
                look = {"marker": MARKERS[number], "color": theme["series"][number],
                        "markeredgecolor": theme["surface"]}
            handles += ax.plot(x, y, linestyle="none", markersize=7, markeredgewidth=1.2, label=LABELS.get(name, name),
                               zorder=3, **look)
        for row in range(1, len(langs)):
            ax.axhline(row - 0.5, color=theme["grid"], linewidth=1, zorder=0)
        ax.axvline(PARITY_LINE, color=theme["axis"], linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(f"E4's limit, {PARITY_LINE}", (PARITY_LINE, 1), xycoords=("data", "axes fraction"), xytext=(5, 5),
                    textcoords="offset points", fontsize=10, color=theme["muted"])
        ax.set_yticks(range(len(langs)), [NAMES[lang] for lang in langs])
        ax.set_ylim(len(langs) - 0.5, -0.5)
        ax.set_xlabel("parity: tokens per FLORES sentence, relative to the same tokenizer's English", color=theme["muted"])
        ax.tick_params(length=0, colors=theme["muted"])
        ax.tick_params(axis="y", labelcolor=theme["ink"])
        ax.grid(axis="x", color=theme["grid"], linewidth=1, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
        ax.spines["bottom"].set_color(theme["axis"])

        def at(y):  # pixels from the top -> figure fraction
            return 1 - y / height

        fig.text(16 / width, at(24), "Parity by language under each merge budget", fontsize=15, weight="bold")
        fig.text(16 / width, at(44), "262,144 tokens, α = 0.3. Lower is better.", color=theme["muted"])
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(10 / width, at(56)), ncols=3, frameon=False,
                   labelcolor=theme["ink"], borderaxespad=0)
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("experiments/E4b/results/settings_rows.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.rows, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

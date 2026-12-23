"""E2 figure: tokens per FLORES sentence relative to English, per language and tokenizer.

Reads ``parity.csv`` only. The colours are a neutral placeholder until the design system exists. Text is kept
as SVG text, so no font is embedded.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NAMES = {
    "en": "English", "hi": "Hindi", "bn": "Bengali", "mr": "Marathi", "te": "Telugu", "ta": "Tamil",
    "gu": "Gujarati", "ur": "Urdu", "kn": "Kannada", "or": "Odia", "ml": "Malayalam", "pa": "Punjabi",
    "as": "Assamese",
}
PARITY_LINE = 1.25
LABEL_ABOVE = 6  # bars this long are outliers and also carry their value
# categorical slots in fixed order, each mode stepped for its own surface
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "axis": "#474747",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    },
}
BAR, GAP, GROUP_GAP = 7, 2, 14  # pixels


def draw(parity_csv: Path, out_dir: Path) -> list[Path]:
    """Write e2_parity_light.svg and e2_parity_dark.svg to ``out_dir`` and return their paths."""
    with parity_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = {(r["tokenizer"], r["short"]): float(r["parity"]) for r in rows}
    tokenizers = list(dict.fromkeys(r["tokenizer"] for r in rows))
    langs = [s for s in dict.fromkeys(r["short"] for r in rows) if s != "en"]  # English is 1.0 by definition
    if len(tokenizers) > len(THEMES["light"]["series"]):
        raise ValueError(f"{len(tokenizers)} tokenizers, but the palette has {len(THEMES['light']['series'])} colours")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e2_parity_{mode}.svg"
        _draw_one(path, theme, values, tokenizers, langs)
        paths.append(path)
    return paths


def _draw_one(path: Path, theme: dict, values: dict, tokenizers: list[str], langs: list[str]) -> None:
    group = len(tokenizers) * (BAR + GAP) + GROUP_GAP
    width, top, bottom, left, right = 860, 96, 40, 96, 24
    plot_height = group * len(langs)
    height = top + plot_height + bottom
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e2", "font.size": 11, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])
        ax = fig.add_axes((left / width, bottom / height, (width - left - right) / width, plot_height / height))
        ax.set_facecolor(theme["surface"])
        for i, lang in enumerate(langs):
            for j, name in enumerate(tokenizers):
                if (name, lang) in values:
                    y = i * group + GROUP_GAP / 2 + j * (BAR + GAP) + BAR / 2
                    value = values[name, lang]
                    ax.barh(y, value, height=BAR, color=theme["series"][j], linewidth=0, zorder=2)
                    if value > LABEL_ABOVE:
                        ax.annotate(f"{value:.1f}×", (value, y), xytext=(4, 0), textcoords="offset points",
                                    va="center", fontsize=9, color=theme["muted"])
        ax.set_ylim(plot_height, 0)
        ax.set_xlim(0, max(max(values.values()) * 1.07, PARITY_LINE * 1.2))
        ax.set_yticks([i * group + group / 2 for i in range(len(langs))], [NAMES.get(s, s) for s in langs])
        ax.tick_params(length=0, colors=theme["muted"])
        ax.tick_params(axis="y", labelcolor=theme["ink"], pad=8)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}×")
        ax.grid(axis="x", color=theme["grid"], linewidth=1, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "left")
        ax.spines["left"].set_color(theme["axis"])
        ax.axvline(PARITY_LINE, color=theme["muted"], linewidth=1.5, dashes=(4, 2.7), zorder=3)
        ax.text(PARITY_LINE, -4, f"{PARITY_LINE}× parity line", color=theme["muted"], ha="center", va="bottom")

        def at(y):  # pixels from the top -> figure fraction
            return 1 - y / height

        fig.text(16 / width, at(24), "Tokens per FLORES sentence, relative to English", fontsize=15, weight="bold")
        fig.text(16 / width, at(44), "The same sentences in each language; English = 1. Lower is cheaper. "
                 "FLORES-200 dev+devtest.", color=theme["muted"])
        handles = [Patch(color=theme["series"][j], label=name) for j, name in enumerate(tokenizers)]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(10 / width, at(52)), ncols=len(handles),
                   frameon=False, labelcolor=theme["ink"], handlelength=0.9, handleheight=0.9,
                   columnspacing=1.2, handletextpad=0.4, borderaxespad=0)
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity", type=Path, default=Path("experiments/E2/results/parity.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.parity, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

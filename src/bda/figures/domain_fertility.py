"""E3 figure: fertility by domain, one group of bars per domain, one bar per tokenizer.

Reads ``domain_fertility.csv`` only. Units differ between domains, so bars compare within a group only, and each
group names its unit. Colours and the light and dark themes are the E2 figure's.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from bda.figures.fertility_parity import BAR, GAP, THEMES

# (domain, part) in the CSV -> group label, with its unit
GROUPS = {
    ("code", "all"): "Code\nper lexeme",
    ("math", "finemath"): "Math\nper LaTeX lexeme",
    ("science", "pes2o"): "Science\nper word",
    ("agentic", "query"): "Agent queries\nper word",
    ("agentic", "calls"): "Tool calls\nper JSON lexeme",
}
GROUP_GAP = 18  # pixels


def draw(table: Path, out_dir: Path) -> list[Path]:
    """Write e3_domain_light.svg and e3_domain_dark.svg to ``out_dir`` and return their paths."""
    with table.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if (r["domain"], r["part"]) in GROUPS]
    values = {(r["domain"], r["part"], r["tokenizer"]): float(r["fertility"]) for r in rows}
    tokenizers = list(dict.fromkeys(r["tokenizer"] for r in rows))
    if len(tokenizers) > len(THEMES["light"]["series"]):
        raise ValueError(f"{len(tokenizers)} tokenizers, but the palette has {len(THEMES['light']['series'])} colours")
    missing = [(*group, name) for group in GROUPS for name in tokenizers if (*group, name) not in values]
    if missing:
        raise ValueError(f"{table}: no value for {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e3_domain_{mode}.svg"
        _draw_one(path, theme, values, tokenizers)
        paths.append(path)
    return paths


def _draw_one(path: Path, theme: dict, values: dict, tokenizers: list[str]) -> None:
    group = len(tokenizers) * (BAR + 4 + GAP) + GROUP_GAP
    width, top, bottom, left, right = 860, 100, 36, 132, 48
    plot_height = group * len(GROUPS)
    height = top + plot_height + bottom
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e3", "font.size": 11, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])
        ax = fig.add_axes((left / width, bottom / height, (width - left - right) / width, plot_height / height))
        ax.set_facecolor(theme["surface"])
        for i, key in enumerate(GROUPS):
            for j, name in enumerate(tokenizers):
                y = i * group + GROUP_GAP / 2 + j * (BAR + 4 + GAP) + (BAR + 4) / 2
                value = values[*key, name]
                ax.barh(y, value, height=BAR + 4, color=theme["series"][j], linewidth=0, zorder=2)
                ax.annotate(f"{value:.2f}", (value, y), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=9, color=theme["muted"])
        ax.set_ylim(plot_height, 0)
        ax.set_xlim(0, max(values.values()) * 1.06)
        ax.set_yticks([i * group + group / 2 for i in range(len(GROUPS))], list(GROUPS.values()))
        ax.tick_params(length=0, colors=theme["muted"])
        ax.tick_params(axis="y", labelcolor=theme["ink"], pad=8)
        ax.grid(axis="x", color=theme["grid"], linewidth=1, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "left")
        ax.spines["left"].set_color(theme["axis"])
        for i in range(1, len(GROUPS)):
            ax.axhline(i * group, color=theme["grid"], linewidth=1, zorder=1)

        def at(y):  # pixels from the top -> figure fraction
            return 1 - y / height

        fig.text(16 / width, at(24), "Tokens per unit, by domain", fontsize=15, weight="bold")
        fig.text(16 / width, at(44), "Each domain has its own unit: compare bars within a group, not between groups. "
                 "Lower is cheaper.", color=theme["muted"])
        handles = [Patch(color=theme["series"][j], label=name) for j, name in enumerate(tokenizers)]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(10 / width, at(56)), ncols=len(handles),
                   frameon=False, labelcolor=theme["ink"], handlelength=0.9, handleheight=0.9,
                   columnspacing=1.2, handletextpad=0.4, borderaxespad=0)
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("experiments/E3/results/domain_fertility.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.table, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

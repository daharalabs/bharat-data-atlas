"""E5 figure: the share of documents each filter keeps, per language, unchanged and with script-aware rules.

Reads ``retention.csv`` only. One pair of panels per filter: the English filter unchanged (datatrove 0.11.0, and
FineWeb-Edu at ``int_score >= 3``; on Indic rows a counterfactual) and our script-aware version. Each panel has its own reference, global English web under the same
filter and variant (dashed), with the 15 points below it shaded; a reference under 15% has no band, as the material-bias
rule cannot be decided there. The hollow marker is our re-implementation with English rules, so that the move from it to
the filled one is the script rules alone.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bda.figures.fertility_parity import NAMES, THEMES

FILTERS = (
    ("edu", "FineWeb-Edu classifier"),
    ("gopher_quality", "Gopher quality"),
    ("c4_default", "C4, datatrove defaults"),
    ("c4_fineweb", "C4, FineWeb arguments"),
)
VARIANTS = (("english-original", "unchanged"), ("script-aware", "script-aware"))
LANGS = ("hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as")
# (slice, label, raw): the pre-filtered web slices first, then raw text, which the reference line does not match
ROWS = [
    ("en_global", "English, global web", False),
    ("en_indian", "English, .in hosts", False),
    *((f"indic_web.{lang}", NAMES[lang], False) for lang in LANGS),
    ("en_parliament", "Parliament English †", True),
    ("hinglish", "Hinglish †", True),
]
ROW, GAP_ROW = 22, 16  # pixels
LEFT, PANEL, INNER, BLOCK = 140, 98, 8, 26
TOP, BOTTOM = 150, 143
MATERIAL = 0.15


def draw(retention_csv: Path, out_dir: Path) -> list[Path]:
    """Write e5_filter_bias_light.svg and e5_filter_bias_dark.svg to ``out_dir`` and return their paths."""
    with Path(retention_csv).open(encoding="utf-8") as handle:
        values = {(r["filter"], r["variant"], r["slice"]): float(r["retention"]) for r in csv.DictReader(handle)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e5_filter_bias_{mode}.svg"
        _draw_one(path, theme, values)
        paths.append(path)
    return paths


def _x_limit(values: dict, filter_name: str) -> float:
    """1 for the heuristics; for the classifier, which keeps a small share, the next tenth above its largest value."""
    if filter_name != "edu":
        return 1.0
    top = max((share for (f, _, name), share in values.items() if f == "edu" and name in dict.fromkeys(
        row[0] for row in ROWS)), default=1.0)
    return min(1.0, (int(top * 10) + 1) / 10)


def _draw_one(path: Path, theme: dict, values: dict) -> None:
    ys, y = [], 0.0
    for i, (_, _, raw) in enumerate(ROWS):
        if raw and not ROWS[i - 1][2]:
            y += GAP_ROW
        ys.append(y + ROW / 2)
        y += ROW
    plot_height = y
    width = LEFT + len(FILTERS) * (2 * PANEL + INNER) + (len(FILTERS) - 1) * BLOCK + 24
    height = TOP + plot_height + BOTTOM
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e5", "font.size": 10.5, "text.color": theme["ink"]}
    colors = {"english-original": theme["series"][1], "script-aware": theme["series"][0]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])

        def down(pixels):  # pixels from the top -> figure fraction
            return 1 - pixels / height

        for block, (filter_name, title) in enumerate(FILTERS):
            block_left = LEFT + block * (2 * PANEL + INNER + BLOCK)
            fig.text(block_left / width, down(TOP - 44), title, fontsize=11, weight="bold")
            limit = _x_limit(values, filter_name)
            for column, (variant, label) in enumerate(VARIANTS):
                left = block_left + column * (PANEL + INNER)
                ax = fig.add_axes((left / width, BOTTOM / height, PANEL / width, plot_height / height))
                ax.set_facecolor(theme["surface"])
                ax.set_xlim(-0.05 * limit, 1.05 * limit)
                ax.set_ylim(plot_height, 0)
                reference = values.get((filter_name, variant, "en_global"))
                fig.text(left / width, down(TOP - 26), label, fontsize=10, color=colors[variant], weight="bold")
                if reference is not None:
                    note = f"ref {reference:.1%}" + ("" if reference >= MATERIAL else ", no band")
                    fig.text(left / width, down(TOP - 11), note, fontsize=9, color=theme["muted"])
                    if reference >= MATERIAL:
                        ax.axvspan(reference - MATERIAL, reference, color=theme["muted"], alpha=0.16, linewidth=0,
                                   zorder=0)
                    ax.axvline(reference, color=theme["muted"], linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
                for (name, _, _), row_y in zip(ROWS, ys, strict=True):
                    ax.plot([0, limit], [row_y, row_y], color=theme["grid"], linewidth=1, zorder=0.5)
                    share = values.get((filter_name, variant, name))
                    ours = values.get((filter_name, "english-ours", name))
                    if variant == "script-aware" and ours is not None:
                        ax.plot(ours, row_y, marker="o", markersize=8.5, markerfacecolor="none",
                                markeredgecolor=theme["ink"], markeredgewidth=1.1, linestyle="none", zorder=4,
                                clip_on=False)
                    if share is None:
                        ax.annotate("n/c", (0, row_y), va="center", fontsize=9, color=theme["muted"],
                                    bbox={"color": theme["surface"], "pad": 0.5}, zorder=3)
                    else:
                        ax.plot(share, row_y, marker="o", markersize=7, color=colors[variant],
                                markeredgecolor=theme["surface"], markeredgewidth=1, linestyle="none", zorder=3,
                                clip_on=False)
                ax.set_yticks([])
                ax.set_xticks([0, limit / 2, limit])
                ax.set_xticklabels([f"{t:.0%}" for t in (0, limit / 2, limit)], fontsize=9)
                for tick, align in zip(ax.get_xticklabels(), ("left", "center", "right"), strict=True):
                    tick.set_horizontalalignment(align)
                ax.tick_params(length=0, colors=theme["muted"])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        for (_, label, _), row_y in zip(ROWS, ys, strict=True):
            fig.text((LEFT - 12) / width, down(TOP + row_y), label, ha="right", va="center")
        fig.text(16 / width, down(26), "What each cleaning filter keeps, by language", fontsize=15, weight="bold")
        fig.text(16 / width, down(48), "Share of documents kept. Dashed line: global English web under the same filter "
                 "and variant; shading: the 15 points below it.", color=theme["muted"])
        fig.text(16 / width, down(65), "Orange: the English filters unchanged (datatrove 0.11.0; FineWeb-Edu "
                 "int_score ≥ 3). Blue: script-aware rules. Ring: our code with English rules.", color=theme["muted"])
        notes = (
            ("Indic rows in orange are a counterfactual, the English recipe reused unchanged: FineWeb routes non-English "
             "out first; FineWeb-2 uses its own language-tuned filters."),
            "Web rows already passed FineWeb's (English) or FineWeb-2's (Indic) own filters: this is a second pass.",
            "† raw text, not pre-filtered: comparing it with the reference line is confounded.",
            ("Hinglish: short chat lines, so the first failing rule is a length minimum; whether the language rules would "
             "also fail them is untested."),
            ("FineWeb-Edu panels use a shorter scale. n/c: no calibrated threshold (too few English passes; Assamese has "
             "no pairs)."),
            "English and Hinglish keep int_score ≥ 3 in the script-aware column: they are not calibrated.",
        )
        for i, note in enumerate(notes):
            fig.text(16 / width, down(TOP + plot_height + 40 + 17 * i), note, fontsize=9.5, color=theme["muted"])
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E5: the filter-bias figure.")
    parser.add_argument("--retention", type=Path, default=Path("experiments/E5/results/retention.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.retention, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

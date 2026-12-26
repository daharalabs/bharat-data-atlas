"""E6 figure: what each source changes, slice by slice, as a heatmap of arms by slices with each arm's target beside it.

Reads a comparison (``compare.csv`` of ``bda.proxy.analyze``, or ``compare_control.csv`` of ``bda.proxy.e6`` with
``--against control``) and ``labels.csv`` (``bda.proxy.e6``). A cell is delta_mean over that slice's δ, clipped at ±3,
blue where bpb is lower than the baseline's. Arms are ordered by their target delta.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Rectangle

from bda.figures.fertility_parity import NAMES, THEMES
from bda.proxy.e6 import NOT_VETOING

CLIP = 3.0  # δ
# the diverging pair: blue (bpb down) and red (bpb up) around a neutral grey, each stepped for its surface
POLES = {"light": ("#257de0", "#efefef", "#ec4647"), "dark": ("#338ced", "#383838", "#eb6263")}
VETO_ORDER = ("en_global", "en_indian", "india_knowledge", "math", "code", "indic.hi", "indic.bn", "indic.mr",
              "indic.te", "indic.ta", "indic.gu", "indic.ur", "indic.kn", "indic.or", "indic.ml", "indic.pa",
              "indic.as", "indic_mean")
SLICE_NAMES = {"en_global": "English, global", "en_indian": "English, Indian", "india_knowledge": "India knowledge",
               "math": "Math", "code": "Code", "indic_mean": "Indic mean", "agentic_json": "Agentic JSON †",
               "pooled": "Pooled †"} | {f"indic.{lang}": name for lang, name in NAMES.items() if lang != "en"}
CELL_W, CELL_H, GAP = 30, 24, 14  # pixels
LEFT, STRIP, RIGHT, TOP, BOTTOM = 236, 230, 20, 190, 84
MARKS = {"better": "▼", "worse": "▲"}
# the baseline of the comparison: its name in the figure, and what a cell is
AGAINST = {"B0": ("B0", "B0 with 10% of its tokens swapped to the source, minus B0"),
           "control": ("the control",
                       ("Each arm minus the dilution control (the same 10% swap, to more of B0's Indic text)"))}


def draw(compare_csv: Path, labels_csv: Path, out_dir: Path, *, against: str = "B0") -> list[Path]:
    """Write e6_source_value_light.svg, _dark.svg and e6_source_value.png (light) to ``out_dir``. ``against`` says
    which baseline ``compare_csv`` is of (``AGAINST``)."""
    with Path(compare_csv).open(encoding="utf-8") as handle:
        cells = {(r["arm"], r["slice"]): r for r in csv.DictReader(handle)}
    with Path(labels_csv).open(encoding="utf-8") as handle:
        arms = sorted(csv.DictReader(handle), key=lambda r: (float(r["target_delta"]), r["arm"]))
    if not arms:
        raise ValueError(f"{labels_csv}: no arm")
    found = {name for _, name in cells}
    columns = [name for name in VETO_ORDER if name in found]
    reported = [name for name in NOT_VETOING if name in found]
    if other := sorted(found - set(columns) - set(reported)):
        raise ValueError(f"{compare_csv}: slices the figure has no place for: {other}")
    if missing := [(a["arm"], name) for a in arms for name in (*columns, *reported) if (a["arm"], name) not in cells]:
        raise ValueError(f"{compare_csv}: no row for {missing[:5]}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e6_source_value_{mode}.svg"
        _draw_one([(path, "svg")] + ([(out_dir / "e6_source_value.png", "png")] if mode == "light" else []),
                  theme, POLES[mode], cells, arms, columns, reported, AGAINST[against])
        paths.append(path)
    return [*paths, out_dir / "e6_source_value.png"]


def _short(arm: str) -> str:
    return arm.removeprefix("E6-")


def _on(colour) -> str:
    """Ink that reads on a cell of ``colour``."""
    r, g, b = colour[:3]
    return "#000000" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "#ffffff"


def _draw_one(outputs: list, theme: dict, poles: tuple, cells: dict, arms: list, columns: list,
              reported: list, against: tuple[str, str]) -> None:
    baseline, what = against
    offsets = [i * CELL_W for i in range(len(columns))]
    offsets += [len(columns) * CELL_W + GAP + i * CELL_W for i in range(len(reported))]
    heat_width = offsets[-1] + CELL_W
    height_plot = len(arms) * CELL_H
    width = LEFT + heat_width + 36 + STRIP + RIGHT
    height = TOP + height_plot + BOTTOM
    colours = LinearSegmentedColormap.from_list("e6", poles)

    def shade(z: float):
        return colours((max(-CLIP, min(CLIP, z)) + CLIP) / (2 * CLIP))

    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e6", "font.size": 10.5, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])

        def down(pixels):  # pixels from the top -> figure fraction
            return 1 - pixels / height

        def axes(left, w, top, h):
            return fig.add_axes((left / width, (height - top - h) / height, w / width, h / height))

        ax = axes(LEFT, heat_width, TOP, height_plot)
        ax.set_xlim(0, heat_width)
        ax.set_ylim(height_plot, 0)
        ax.axis("off")
        for row, arm in enumerate(arms):
            y = row * CELL_H
            for x, name in zip(offsets, (*columns, *reported), strict=True):
                cell = cells[arm["arm"], name]
                colour = shade(float(cell["delta_mean"]) / float(cell["delta_threshold"]))
                ax.add_patch(Rectangle((x + 1, y + 1), CELL_W - 2, CELL_H - 2, color=to_hex(colour), linewidth=0))
                if mark := MARKS.get(cell["verdict"]):
                    ax.text(x + CELL_W / 2, y + CELL_H / 2, mark, ha="center", va="center", fontsize=9,
                            color=_on(colour))
                if name == arm["target"]:
                    ax.add_patch(Rectangle((x + 1, y + 1), CELL_W - 2, CELL_H - 2, fill=False,
                                           edgecolor=theme["ink"], linewidth=2, zorder=3))
            seeds = int(arm["seeds"])
            fig.text((LEFT - 10) / width, down(TOP + y + CELL_H / 2), f"{_short(arm['arm'])} ({seeds})", ha="right",
                     va="center")
        for x, name in zip(offsets, (*columns, *reported), strict=True):
            fig.text((LEFT + x + CELL_W / 2) / width, down(TOP - 6), SLICE_NAMES.get(name, name), rotation=90,
                     ha="center", va="bottom", fontsize=9.5)

        _draw_strip(axes(LEFT + heat_width + 36, STRIP, TOP, height_plot), theme, poles, cells, arms)
        fig.text((LEFT + heat_width + 36) / width, down(TOP - 22), f"Target slice, bpb vs {baseline}", weight="bold")
        fig.text((LEFT + heat_width + 36) / width, down(TOP - 8), "dot and 95% CI; tick: −δ", fontsize=9,
                 color=theme["muted"])

        fig.text(16 / width, down(26), "E6: what each source changes, slice by slice", fontsize=15, weight="bold")
        fig.text(16 / width, down(48), f"{what}, in units of the slice's δ (clipped at ±3δ). Arm names carry their "
                 "seeds.", color=theme["muted"])
        # the colour key
        steps = 60
        key = axes(16, 180, 66, 10)
        key.set_xlim(-CLIP, CLIP)
        key.set_ylim(0, 1)
        for i in range(steps):
            low = -CLIP + i * 2 * CLIP / steps
            key.add_patch(Rectangle((low, 0), 2 * CLIP / steps, 1, color=to_hex(shade(low + CLIP / steps)),
                                    linewidth=0))
        key.set_yticks([])
        key.set_xticks([-CLIP, -1, 1, CLIP], ["−3δ", "−δ", "+δ", "+3δ"])
        key.tick_params(length=0, labelsize=9, colors=theme["muted"])
        for spine in key.spines.values():
            spine.set_visible(False)
        fig.text(212 / width, down(71), f"blue: lower bpb than {baseline} (better); red: higher (worse)", va="center",
                 color=theme["muted"])
        notes = (("▼ better, ▲ worse: the 95% CI excludes 0 and the change is larger than δ. Outline: the arm's target "
                  "slice."),
                 "† shown, not in the veto: agentic_json (its interval is too narrow) and pooled, which includes it.",
                 "measured: 100M-token proxy, paired bootstrap over eval documents. Arms swap tokens, not words.")
        for i, note in enumerate(notes):
            fig.text(16 / width, down(TOP + height_plot + 36 + 16 * i), note, fontsize=9.5, color=theme["muted"])
        for path, fmt in outputs:
            metadata = {"Date": None, "Creator": None} if fmt == "svg" else {"Software": None}
            fig.savefig(path, format=fmt, metadata=metadata, dpi=72 if fmt == "svg" else 144)
        plt.close(fig)


def _draw_strip(ax, theme: dict, poles: tuple, cells: dict, arms: list) -> None:
    ax.set_facecolor(theme["surface"])
    values = []
    for row, arm in enumerate(arms):
        y = row * CELL_H + CELL_H / 2
        delta = float(cells[arm["arm"], arm["target"]]["delta_threshold"])
        mean, low, high = (float(arm[k]) for k in ("target_delta", "target_ci_low", "target_ci_high"))
        values += [mean, low, high, -delta]
        colour = {"better": poles[0], "worse": poles[2]}.get(arm["target_verdict"], theme["muted"])
        ax.plot([-delta, -delta], [y - 6, y + 6], color=theme["axis"], linewidth=1.5, zorder=1)
        ax.plot([low, high], [y, y], color=colour, linewidth=2, zorder=2)
        ax.plot(mean, y, marker="o", markersize=8, color=colour, markeredgecolor=theme["surface"], zorder=3)
    reach = 1.15 * max(abs(v) for v in values)
    ax.set_xlim(-reach, reach)
    ax.set_ylim(len(arms) * CELL_H, 0)
    ax.axvline(0, color=theme["muted"], linewidth=1, zorder=0)
    ax.set_yticks([])
    ax.locator_params(axis="x", nbins=4)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:+g}" if x else "0")
    ax.tick_params(length=0, labelsize=9, colors=theme["muted"])
    ax.grid(axis="x", color=theme["grid"], linewidth=1, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E6: the per-source value figure.")
    parser.add_argument("--compare", type=Path, default=Path("experiments/E6/results/compare.csv"))
    parser.add_argument("--labels", type=Path, default=Path("experiments/E6/results/labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--against", choices=sorted(AGAINST), default="B0", help="the baseline of --compare")
    args = parser.parse_args(argv)
    for path in draw(args.compare, args.labels, args.out, against=args.against):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

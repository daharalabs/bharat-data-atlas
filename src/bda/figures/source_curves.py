"""E6 curve figure: each arm's target slice against B0 at the checkpoint steps and the last, one panel an arm.

Reads ``curves.csv`` and ``labels.csv`` (``bda.proxy.e6``). A dot is the arm's bpb minus B0's of the same seed, the mean
over seeds; the band is B0's three seeds around their mean. A missing curve point is left out, never filled in: a dot
with a seed short is hollow, a step without three B0 seeds has no band, and the figure lists what is missing.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from bda.figures.fertility_parity import THEMES
from bda.figures.source_value import SLICE_NAMES
from bda.proxy.analyze import B0_SEEDS
from bda.proxy.e6 import BASELINE, missing_points

COLUMNS = 4
PANEL_W, PANEL_H, GAP_X, GAP_Y = 210, 112, 34, 64  # pixels
LEFT, RIGHT, TOP, BOTTOM = 70, 20, 112, 60
PER_LINE = 4  # missing points named on a line of the note


@dataclass(frozen=True)
class Point:
    step: int
    delta: float | None  # None: no seed has both the arm's point and B0's
    whole: bool  # every seed of the arm is in delta
    band: tuple[float, float] | None  # None: B0 lacks a seed here


def series(curves: pd.DataFrame, arm: str, name: str) -> list[Point]:
    """The points of ``arm`` on the slice ``name``, by step."""
    rows = curves[curves["slice"] == name]
    own, base = (rows[rows["arm"] == a] for a in (arm, BASELINE))
    ours, theirs = ({(r.seed, r.step): r.bpb for r in part.itertuples() if r.point == "scored"}
                    for part in (own, base))
    seeds = sorted(set(own["seed"]))
    points = []
    for step in sorted(set(own["step"])):
        paired = [ours[s, step] - theirs[s, step] for s in seeds if (s, step) in ours and (s, step) in theirs]
        values = [theirs[s, step] for s in sorted(set(base["seed"])) if (s, step) in theirs]
        band = None
        if len(values) == B0_SEEDS:
            mean = sum(values) / len(values)
            band = (min(values) - mean, max(values) - mean)
        points.append(Point(int(step), sum(paired) / len(paired) if paired else None, len(paired) == len(seeds), band))
    return points


def draw(curves_csv: Path, labels_csv: Path, out_dir: Path) -> list[Path]:
    """Write e6_curves_light.svg and e6_curves_dark.svg to ``out_dir`` and return their paths."""
    curves = pd.read_csv(curves_csv)
    with Path(labels_csv).open(encoding="utf-8") as handle:
        # ordered by what the panels plot, the delta against B0 (target_delta is against the control)
        arms = sorted(csv.DictReader(handle), key=lambda r: (float(r["b0_target_delta"]), r["arm"]))
    if not arms:
        raise ValueError(f"{labels_csv}: no arm")
    panels = []
    for row in arms:
        arm, target = row["arm"], row["target"]
        if not (points := series(curves, arm, target)):
            raise ValueError(f"{curves_csv}: no rows of {arm} on {target}")
        panels.append((arm, target, len(set(curves.loc[curves["arm"] == arm, "seed"])), points))
    missing = missing_points(curves)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, theme in THEMES.items():
        path = out_dir / f"e6_curves_{mode}.svg"
        _draw_one(path, theme, panels, missing)
        paths.append(path)
    return paths


def _draw_one(path: Path, theme: dict, panels: list, missing: list[str]) -> None:
    rows = -(-len(panels) // COLUMNS)
    notes = []
    if missing:
        notes = ["Missing curve points, left out (hollow dot: a seed short; no band: a B0 seed missing):"]
        notes += [", ".join(missing[i:i + PER_LINE]) for i in range(0, len(missing), PER_LINE)]
    width = LEFT + COLUMNS * PANEL_W + (COLUMNS - 1) * GAP_X + RIGHT
    height = TOP + rows * PANEL_H + (rows - 1) * GAP_Y + BOTTOM + 16 * len(notes)
    # one scale for every panel
    values = [v for *_, points in panels for p in points for v in (p.delta, *(p.band or ())) if v is not None]
    reach = 1.15 * max((abs(v) for v in values), default=0.01) or 0.01
    style = {"svg.fonttype": "none", "svg.hashsalt": "bda-e6-curves", "font.size": 10.5, "text.color": theme["ink"]}
    with plt.rc_context(style):
        # at 72 dpi one point is one pixel
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor=theme["surface"])

        def down(pixels):  # pixels from the top -> figure fraction
            return 1 - pixels / height

        for i, (arm, target, seeds, points) in enumerate(panels):
            row, column = divmod(i, COLUMNS)
            left, top = LEFT + column * (PANEL_W + GAP_X), TOP + row * (PANEL_H + GAP_Y)
            fig.text(left / width, down(top - 22), arm.removeprefix("E6-"), weight="bold")
            fig.text(left / width, down(top - 8), f"{SLICE_NAMES.get(target, target)}, {seeds} seeds", fontsize=9,
                     color=theme["muted"])
            ax = fig.add_axes((left / width, (height - top - PANEL_H) / height, PANEL_W / width, PANEL_H / height))
            _draw_panel(ax, theme, points, reach, first_column=column == 0)
        fig.text(16 / width, down(26), "E6: each arm's target slice during training, against B0", fontsize=15,
                 weight="bold")
        fig.text(16 / width, down(48), "bpb minus B0's of the same seed (below 0: better than B0), at the checkpoint "
                 "steps and the last. Band: B0's three seeds around their mean.", color=theme["muted"])
        fig.text(16 / width, down(65), "measured: 100M-token proxy, the first 100 documents of each eval slice; not "
                 "part of the rule.", color=theme["muted"])
        for i, note in enumerate(notes):
            fig.text(16 / width, down(height - 16 * (len(notes) - i)), note, fontsize=9.5, color=theme["ink"])
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)


def _draw_panel(ax, theme: dict, points: list[Point], reach: float, *, first_column: bool) -> None:
    ax.set_facecolor(theme["surface"])
    nan = float("nan")
    steps = [p.step for p in points]
    low, high = ([p.band[i] if p.band else nan for p in points] for i in (0, 1))
    ax.fill_between(steps, low, high, color=theme["muted"], alpha=0.25, linewidth=0, zorder=1)
    for p in points:  # a step alone between two without a band still shows its own
        if p.band:
            ax.plot([p.step, p.step], p.band, color=theme["muted"], alpha=0.45, linewidth=5, solid_capstyle="butt",
                    zorder=1)
    ax.axhline(0, color=theme["muted"], linewidth=1, zorder=2)
    colour = theme["series"][0]
    ax.plot(steps, [nan if p.delta is None else p.delta for p in points], color=colour, linewidth=2, zorder=3)
    for p in points:
        if p.delta is not None:
            ax.plot(p.step, p.delta, marker="o", markersize=8, zorder=4, clip_on=False,
                    markerfacecolor=colour if p.whole else theme["surface"],
                    markeredgecolor=theme["surface"] if p.whole else colour, markeredgewidth=1.5)
    pad = 0.08 * (steps[-1] - steps[0] or 1)
    ax.set_xlim(steps[0] - pad, steps[-1] + pad)
    ax.set_ylim(-reach, reach)
    ax.set_xticks(steps, [f"{s:,}" for s in steps[:-1]] + ["final"])
    ax.locator_params(axis="y", nbins=4)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:+g}" if y else "0")
    ax.tick_params(length=0, labelsize=9, colors=theme["muted"], labelleft=first_column)
    ax.grid(axis="y", color=theme["grid"], linewidth=1, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E6: the curve figure.")
    parser.add_argument("--curves", type=Path, default=Path("experiments/E6/results/curves.csv"))
    parser.add_argument("--labels", type=Path, default=Path("experiments/E6/results/labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    for path in draw(args.curves, args.labels, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

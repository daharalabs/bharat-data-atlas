"""The E6 curve figure is drawn from curves.csv and labels.csv: each arm's target slice against B0 and its seeds."""
import pandas as pd
import pytest

from bda.figures import source_curves
from bda.proxy import e6

STEPS = (4272, 5188, 6103)
B0 = {1234: -0.002, 1235: 0.0, 1236: 0.002}  # each seed's bpb around 1.0
ARMS = {"E6-alpha": ("indic_mean", -0.01), "E6-beta": ("en_indian", 0.02)}  # target, bpb minus B0's of the same seed


def results(tmp_path, missing=()):
    rows = []
    runs = [("B0", seed, B0[seed]) for seed in B0]
    runs += [(arm, seed, B0[seed] + shift) for arm, (_, shift) in ARMS.items() for seed in (1234, 1235)]
    for arm, seed, shift in runs:
        for step in STEPS:
            gone = (arm, seed, step) in missing
            for name in ("indic_mean", "en_indian"):
                rows.append({"arm": arm, "seed": seed, "step": step, "slice": name,
                             "bpb": None if gone else 1.0 + shift, "docs": 0 if gone else 100,
                             "point": "missing" if gone else "scored"})
    pd.DataFrame(rows, columns=e6.CURVE_COLUMNS).to_csv(tmp_path / "curves.csv", index=False)
    # target_delta is against the control (bda.proxy.e6), here in the other order than against B0
    pd.DataFrame([{"arm": arm, "target": target, "target_delta": -shift, "b0_target_delta": shift}
                  for arm, (target, shift) in ARMS.items()]).to_csv(tmp_path / "labels.csv", index=False)
    return tmp_path / "curves.csv", tmp_path / "labels.csv"


def test_series_pairs_seeds_and_bands_b0(tmp_path):
    curves, _ = results(tmp_path)
    found = source_curves.series(pd.read_csv(curves), "E6-alpha", "indic_mean")
    assert [p.step for p in found] == list(STEPS)
    for point in found:
        assert point.delta == pytest.approx(-0.01) and point.whole
        assert point.band == pytest.approx((-0.002, 0.002))


def test_series_leaves_out_what_is_missing(tmp_path):
    missing = {("E6-alpha", 1235, 5188), ("B0", 1236, 4272), ("E6-alpha", 1234, 6103), ("E6-alpha", 1235, 6103)}
    curves, _ = results(tmp_path, missing)
    first, middle, last = source_curves.series(pd.read_csv(curves), "E6-alpha", "indic_mean")
    assert first.band is None and first.whole and first.delta == pytest.approx(-0.01)  # two B0 seeds are not three
    assert not middle.whole and middle.delta == pytest.approx(-0.01)  # one seed of two
    assert last.delta is None and last.band is not None


def test_figure_renders_from_a_fixture(tmp_path):
    curves, labels = results(tmp_path)
    paths = source_curves.draw(curves, labels, tmp_path / "figures")
    assert [p.name for p in paths] == ["e6_curves_light.svg", "e6_curves_dark.svg"]
    light, dark = (p.read_text() for p in paths)
    for svg in (light, dark):
        for text in ("alpha", "beta", "Indic mean", "English, Indian", "4,272", "5,188", "final"):
            assert text in svg
        assert "Missing" not in svg and "@font-face" not in svg
    assert light != dark
    assert [p.read_text() for p in source_curves.draw(curves, labels, tmp_path / "again")] == [light, dark]


def test_figure_orders_its_panels_by_what_it_plots_the_delta_against_b0(tmp_path):
    curves, labels = results(tmp_path)
    light = source_curves.draw(curves, labels, tmp_path / "figures")[0].read_text()
    assert light.index("alpha") < light.index("beta")  # -0.01 before +0.02 against B0


def test_figure_names_the_missing_points(tmp_path):
    curves, labels = results(tmp_path, {("E6-beta", 1235, 5188), ("B0", 1236, 4272)})
    light = source_curves.draw(curves, labels, tmp_path / "figures")[0].read_text()
    assert "Missing" in light
    for point in ("E6-beta/1235 step 5188", "B0/1236 step 4272"):
        assert point in light

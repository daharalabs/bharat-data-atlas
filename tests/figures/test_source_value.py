"""The E6 figure is drawn from compare.csv and labels.csv alone: two SVGs and a PNG that name every arm."""
import pandas as pd
import pytest

from bda.figures import source_value
from bda.proxy import analyze, e6

SLICES = ("agentic_json", "en_global", "en_indian", "indic.bn", "indic.hi")
TARGETS = {"E6-alpha": "indic_mean", "E6-beta": "en_indian", "E6-gamma": "indic_mean"}


def results(tmp_path):
    rows = []
    for i, arm in enumerate(TARGETS):
        for name in (*SLICES, "indic_mean", "pooled"):
            mean = 0.03 * (i - 1) if name != "agentic_json" else 0.001
            rows.append({"arm": arm, "slice": name, "delta_mean": mean, "ci_low": mean - 0.001,
                         "ci_high": mean + 0.001, "seeds": 2, "delta_threshold": 0.005, "note": "",
                         "verdict": analyze.verdict(mean, mean - 0.001, mean + 0.001, 0.005)})
    table = pd.DataFrame(rows, columns=analyze.COLUMNS)
    table.to_csv(tmp_path / "compare.csv", index=False)
    e6.label_arms(table, TARGETS, slices=sorted(set(table["slice"]))).to_csv(tmp_path / "labels.csv", index=False)
    return tmp_path / "compare.csv", tmp_path / "labels.csv"


def test_figure_writes_svgs(tmp_path):
    compare, labels = results(tmp_path)
    paths = source_value.draw(compare, labels, tmp_path / "figures")
    assert [p.name for p in paths] == ["e6_source_value_light.svg", "e6_source_value_dark.svg", "e6_source_value.png"]
    light, dark = (p.read_text() for p in paths[:2])
    for svg in (light, dark):
        for label in ("alpha (2)", "beta (2)", "gamma (2)", "Hindi", "Agentic JSON †", "Pooled †", "▼", "▲"):
            assert label in svg  # text stays text
        assert "@font-face" not in svg
    assert light != dark
    assert paths[2].read_bytes().startswith(b"\x89PNG")
    again = source_value.draw(compare, labels, tmp_path / "again")
    assert [p.read_bytes() for p in again] == [p.read_bytes() for p in paths]


def test_figure_refuses_a_missing_row_and_an_unknown_slice(tmp_path):
    compare, labels = results(tmp_path)
    table = pd.read_csv(compare, keep_default_na=False)
    table[~((table["arm"] == "E6-beta") & (table["slice"] == "indic.hi"))].to_csv(compare, index=False)
    with pytest.raises(ValueError, match="no row"):
        source_value.draw(compare, labels, tmp_path / "figures")
    table.assign(slice=table["slice"].replace("indic.hi", "new")).to_csv(compare, index=False)
    with pytest.raises(ValueError, match="no place"):
        source_value.draw(compare, labels, tmp_path / "figures")


@pytest.mark.parametrize(("sign", "verdict", "pole"), [(-1, "better", 0), (1, "worse", 2)])
def test_figure_colours_lower_bpb_as_better_and_higher_as_worse(tmp_path, sign, verdict, pole):
    """Every cell and the target dot past the clip: only that direction's pole is painted."""
    compare, labels = results(tmp_path)
    table = pd.read_csv(compare, keep_default_na=False)
    table = table.assign(delta_mean=sign * 0.04, ci_low=sign * 0.04 - 0.001, ci_high=sign * 0.04 + 0.001,
                         verdict=verdict)
    table.to_csv(compare, index=False)
    e6.label_arms(table, TARGETS, slices=sorted(set(table["slice"]))).to_csv(labels, index=False)
    paths = source_value.draw(compare, labels, tmp_path / "figures")
    for mode, path in zip(("light", "dark"), paths, strict=False):
        svg = path.read_text()
        assert source_value.POLES[mode][pole] in svg
        assert source_value.POLES[mode][2 - pole] not in svg
    # the poles themselves: blue for better, red for worse
    for better, _, worse in source_value.POLES.values():
        assert int(better[5:7], 16) > int(better[1:3], 16) and int(worse[1:3], 16) > int(worse[5:7], 16)

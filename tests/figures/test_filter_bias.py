"""E5's figure, from a retention table written here."""

import csv

from bda.figures.filter_bias import draw

FILTERS = ("edu", "gopher_quality", "c4_default", "c4_fineweb")


def _rows():
    rows = []
    for filter_name in FILTERS:
        variants = ("english-original", "script-aware") + (() if filter_name == "edu" else ("english-ours",))
        for variant in variants:
            reference = 0.09 if filter_name == "edu" else 0.8  # too low for a 15-point band under edu
            for name, share in (("en_global", reference), ("en_indian", 0.7), ("indic_web.hi", 0.05),
                                ("indic_web.as", 0.05), ("en_parliament", 0.1), ("hinglish", 0.0)):
                if filter_name == "edu" and variant == "script-aware" and name == "indic_web.as":
                    continue  # no calibrated threshold
                rows.append({"slice": name, "filter": filter_name, "variant": variant, "retention": share})
    return rows


def test_draw_writes_light_and_dark_with_every_filter_row_and_the_confound_note(tmp_path):
    path = tmp_path / "retention.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["slice", "filter", "variant", "retention"])
        writer.writeheader()
        writer.writerows(_rows())
    paths = draw(path, tmp_path / "figures")
    assert [p.name for p in paths] == ["e5_filter_bias_light.svg", "e5_filter_bias_dark.svg"]
    for svg in (p.read_text(encoding="utf-8") for p in paths):
        for text in ("FineWeb-Edu", "Gopher quality", "C4, datatrove defaults", "C4, FineWeb", "Hindi", "Assamese"):
            assert text in svg
        assert "script-aware" in svg and "raw text" in svg and "n/c" in svg and "no band" in svg
        # the orange Indic rows are not anyone's pipeline, and Hinglish's drop is only known to be a length rule
        assert "counterfactual" in svg and "routes non-English out first" in svg and "as published" not in svg
        assert "length minimum" in svg

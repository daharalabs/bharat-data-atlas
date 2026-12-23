"""The parity figure is drawn from parity.csv alone, in a light and a dark variant."""
import pytest

from bda.figures import fertility_parity

CSV = """tokenizer,lang,short,sentences,tokens,tokens_per_sentence,parity,revision,tag
o200k,eng_Latn,en,4,20,5.0,1.0,r,measured
o200k,hin_Deva,hi,4,30,7.5,1.5,r,measured
gemma-4,eng_Latn,en,4,20,5.0,1.0,r,measured
gemma-4,hin_Deva,hi,4,24,6.0,1.2,r,measured
"""


def test_writes_light_and_dark_svg(tmp_path):
    (tmp_path / "parity.csv").write_text(CSV)
    paths = fertility_parity.draw(tmp_path / "parity.csv", tmp_path / "figures")
    assert [p.name for p in paths] == ["e2_parity_light.svg", "e2_parity_dark.svg"]
    light, dark = (p.read_text() for p in paths)
    for svg in (light, dark):
        for label in ("o200k", "gemma-4", "Hindi", "1.25"):
            assert label in svg  # text stays text: no glyph outlines, no embedded font
        assert "@font-face" not in svg
    assert light != dark
    assert [p.read_text() for p in fertility_parity.draw(tmp_path / "parity.csv", tmp_path / "again")] == [light, dark]


def test_refuses_more_series_than_the_palette_has(tmp_path):
    rows = "".join(f"t{i},eng_Latn,en,4,20,5.0,1.0,r,measured\n" for i in range(9))
    (tmp_path / "parity.csv").write_text(CSV.splitlines()[0] + "\n" + rows)
    with pytest.raises(ValueError, match="palette"):
        fertility_parity.draw(tmp_path / "parity.csv", tmp_path / "figures")

from bda.figures.budget_parity import draw


def test_draw_writes_light_and_dark_with_every_setting_and_the_limit(tmp_path):
    rows = tmp_path / "settings_rows.csv"
    rows.write_text("setting,parity_ur,parity_pa\nE4,1.30,1.33\nS0,1.30,1.33\nS1,1.26,1.27\n", encoding="utf-8")
    paths = draw(rows, tmp_path / "figures")
    assert [p.name for p in paths] == ["e4b_parity_light.svg", "e4b_parity_dark.svg"]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "Punjabi" in text and "Urdu" in text and "E4, one BPE" in text and "control" in text
        assert "S1, Arabic" in text and "1.25" in text

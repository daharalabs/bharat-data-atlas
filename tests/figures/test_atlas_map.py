import json

from bda.figures.atlas_map import draw, groups

AUDITS = {
    "alpha": {"origin": "human", "status": "green", "languages": {"hi": {"clean_chars": 3_000_000},
                                                                 "bn": {"clean_chars": 1_000_000}}},
    "beta": {"origin": "synthetic", "status": "amber", "languages": {"en": {"clean_chars": 20_000_000}}},
    "gamma": {"origin": "human", "status": "green", "languages": {"all": {"not sampled": "unreachable"}}},
}


def test_groups_sum_clean_chars_by_origin_and_status():
    assert groups(AUDITS) == {
        ("human", "green"): [("alpha", 4_000_000, 2)],
        ("synthetic", "amber"): [("beta", 20_000_000, 1)],
    }


def test_draw_writes_light_and_dark_from_audits_json(tmp_path):
    path = tmp_path / "audits.json"
    path.write_text(json.dumps(AUDITS), encoding="utf-8")
    paths = draw(path, tmp_path)
    assert [p.name for p in paths] == ["atlas_map_light.svg", "atlas_map_dark.svg"]
    for svg in paths:
        text = svg.read_text(encoding="utf-8")
        assert "alpha (2)" in text
        assert "synthetic, amber" in text
        assert "gamma" in text  # listed as not sampled


def test_a_source_downgraded_to_red_or_hold_is_still_drawn(tmp_path):
    path = tmp_path / "audits.json"
    audits = {name: {"origin": "human", "status": name, "languages": {"hi": {"clean_chars": 1_000_000}}}
              for name in ("hold", "red", "green")}
    path.write_text(json.dumps(audits), encoding="utf-8")
    assert [status for _, status in groups(audits)] == ["green", "red", "hold"]
    text = draw(path, tmp_path)[0].read_text(encoding="utf-8")
    assert "human, red" in text and "human, hold" in text

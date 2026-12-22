from bda.figures.vocab_knee import draw


def test_draw_writes_light_and_dark_with_the_chosen_size(tmp_path):
    sweep = tmp_path / "sweep.csv"
    sweep.write_text("alpha,vocab,mean_indic_fertility,chosen\n0.3,65536,2.5,0\n0.3,98304,2.2,1\n0.5,65536,2.6,0\n"
                     "0.5,98304,2.3,0\n", encoding="utf-8")
    references = tmp_path / "references.csv"
    references.write_text("tokenizer,vocab,mean_indic_fertility\ngemma-4,262144,2.7\n", encoding="utf-8")
    paths = draw(sweep, references, tmp_path / "figures")
    assert [p.name for p in paths] == ["e4_knee_light.svg", "e4_knee_dark.svg"]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "Gemma 4 2.70" in text and "chosen: 98,304, alpha 0.3" in text and "ours, alpha 0.5" in text


def test_draw_says_so_when_no_size_is_chosen(tmp_path):
    sweep = tmp_path / "sweep.csv"
    sweep.write_text("alpha,vocab,mean_indic_fertility,chosen\n0.3,65536,2.5,0\n", encoding="utf-8")
    references = tmp_path / "references.csv"
    references.write_text("tokenizer,vocab,mean_indic_fertility\n", encoding="utf-8")
    text = draw(sweep, references, tmp_path)[0].read_text(encoding="utf-8")
    assert "passes the decision rule" in text and "chosen:" not in text

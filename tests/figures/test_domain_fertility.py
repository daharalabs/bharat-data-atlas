"""The domain figure is drawn from domain_fertility.csv alone, in a light and a dark variant."""
import pytest

from bda.figures import domain_fertility

HEADER = "domain,part,tokenizer,unit,fertility,tokens_per_char\n"
ROWS = [
    ("code", "all", "code"), ("math", "finemath", "latex"), ("science", "pes2o", "word"),
    ("agentic", "query", "word"), ("agentic", "calls", "json"),
]


def table(tokenizers):
    return HEADER + "".join(
        f"{domain},{part},{name},{unit},{1.5 + i / 10},0.3\n"
        for domain, part, unit in ROWS for i, name in enumerate(tokenizers)
    )


def test_writes_light_and_dark_svg(tmp_path):
    path = tmp_path / "domain_fertility.csv"
    path.write_text(table(["o200k", "gemma-4"]) + "code,python,o200k,code,9.0,0.3\neval,mbpp,o200k,,,0.3\n")
    paths = domain_fertility.draw(path, tmp_path / "figures")
    assert [p.name for p in paths] == ["e3_domain_light.svg", "e3_domain_dark.svg"]
    light, dark = (p.read_text() for p in paths)
    for svg in (light, dark):
        for label in ("o200k", "gemma-4", "Code", "per lexeme", "Science", "per word", "1.60"):
            assert label in svg
        assert "@font-face" not in svg
    assert light != dark
    assert [p.read_text() for p in domain_fertility.draw(path, tmp_path / "again")] == [light, dark]


def test_refuses_a_missing_bar(tmp_path):
    path = tmp_path / "domain_fertility.csv"
    path.write_text(table(["o200k"]).replace("science,pes2o,o200k,word,1.5,0.3\n", ""))
    with pytest.raises(ValueError, match="science"):
        domain_fertility.draw(path, tmp_path / "figures")

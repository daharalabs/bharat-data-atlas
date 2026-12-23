from bda.atlas.cards import main, render_card, write_cards
from bda.atlas.registry import Source
from bda.audit import AUDIT_VERSION

SOURCE = Source(
    id="alpha",
    name="Alpha Corpus",
    url="https://example.org/alpha",
    hf_id="org/alpha",
    licence="CC-BY-4.0",
    gated="no",
    origin="human",
    stages=("PT", "MID"),
    status="green",
    reason="Open Hindi web text.",
    course_ref="transcript L446; widget 11",
    languages=("hi", "bn"),
    sample=None,
)


def test_card_has_licence_and_status_table():
    card = render_card(SOURCE, None)
    assert card.startswith("# Alpha Corpus\n")
    assert "| Licence | CC-BY-4.0 |" in card
    assert "| Status | green |" in card
    assert "| Gated | no |" in card
    assert "| Origin | human |" in card
    assert "| Stages | PT, MID |" in card
    assert "| Course reference | transcript L446; widget 11 |" in card
    assert "## Why\n\nOpen Hindi web text." in card
    assert "## Audit\n\n_not yet measured_" in card


def test_card_renders_audit_as_table():
    audit = {"setup": "200 docs, Mac, 2026-12-22", "docs": 200, "dup_rate": 0.0125, "pii_hits": {"pan": 0, "email": 3}}
    card = render_card(SOURCE, audit)
    assert "_not yet measured_" not in card
    assert "200 docs, Mac, 2026-12-22\n\n| Measure | Value (measured) |" in card
    assert "| docs | 200 |" in card
    assert "| dup_rate | 0.0125 |" in card
    assert "| pii_hits | pan: 0, email: 3 |" in card
    assert "| setup |" not in card


def test_card_escapes_pipes():
    assert "| note | a \\| b |" in render_card(SOURCE, {"note": "a | b"})


def test_write_cards(tmp_path):
    out = tmp_path / "cards"
    write_cards([SOURCE], {"alpha": {"docs": 1}}, out)
    assert "| docs | 1 |" in (out / "alpha.md").read_text(encoding="utf-8")


def test_cli_writes_one_card_per_source(tmp_path):
    registry = tmp_path / "sources.yaml"
    registry.write_text(
        "- {id: alpha, name: A, url: 'https://example.org', hf_id: null, licence: MIT, gated: 'no', origin: human,"
        " stages: [PT], status: green, reason: r, course_ref: null, languages: [], sample: null}\n",
        encoding="utf-8",
    )
    out = tmp_path / "cards"
    assert main(["--registry", str(registry), "--out", str(out)]) == 0
    assert [p.name for p in out.iterdir()] == ["alpha.md"]


def test_card_renders_per_language_audit_as_a_table_with_manifest_hashes():
    audit = {
        "setup": "setup line",
        "languages": {
            "hi": {"docs": 2, "exact_dup_rate": 0.5, "manifest_sha256": "ab" * 32, "sample_date": "2026-12-23"},
            "bn": {"not sampled": "unreachable"},
        },
    }
    card = render_card(SOURCE, audit)
    assert "setup line" in card
    assert "| lang | docs | exact_dup_rate |" in card
    assert "| hi | 2 | 0.5 |" in card
    assert f"| hi | {'ab' * 32} | 2026-12-23 |" in card
    assert "bn: unreachable" in card


def test_cli_keeps_measured_audits(tmp_path):
    registry = tmp_path / "atlas" / "sources.yaml"
    registry.parent.mkdir()
    registry.write_text(
        "- {id: alpha, name: A, url: 'https://example.org', hf_id: null, licence: MIT, gated: 'no', origin: human,"
        " stages: [PT], status: green, reason: r, course_ref: null, languages: [], sample: null}\n",
        encoding="utf-8",
    )
    audits = tmp_path / "experiments" / "E1" / "results" / "audits.json"
    audits.parent.mkdir(parents=True)
    audits.write_text('{"alpha": {"docs": 7}}', encoding="utf-8")
    assert main(["--registry", str(registry), "--out", str(tmp_path / "cards")]) == 0
    assert "| docs | 7 |" in (tmp_path / "cards" / "alpha.md").read_text(encoding="utf-8")


def test_card_flags_a_sample_drawn_with_the_older_reader():
    measured = {"docs": 1, "manifest_sha256": "ab" * 32}
    old = {"languages": {"hi": {**measured, "reader": "datasets text loader (older reader)"}}}
    new = {"languages": {"hi": {**measured, "reader": "text-lines/1"}}}
    assert "Sampled with an older text reader (hi)" in render_card(SOURCE, old)
    assert "older text reader" not in render_card(SOURCE, new)


def test_card_says_which_languages_were_measured_under_older_definitions():
    audit = {"languages": {"hi": {"docs": 1}, "bn": {"docs": 1, "audit_version": AUDIT_VERSION},
                           "ta": {"docs": 1, "audit_version": AUDIT_VERSION - 1}, "te": {"not sampled": "x"}}}
    card = render_card(SOURCE, audit)
    assert "Older definitions (hi, ta):" in card and "any first digit" in card
    current = {"languages": {"bn": {"docs": 1, "audit_version": AUDIT_VERSION}}}
    assert "Older definitions" not in render_card(SOURCE, current)

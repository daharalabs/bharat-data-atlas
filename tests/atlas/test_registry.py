from dataclasses import replace
from pathlib import Path

import pytest

from bda.atlas.registry import Source, load_registry, main, validate

REGISTRY = Path(__file__).parents[2] / "atlas" / "sources.yaml"

FIXTURE = """\
- id: alpha
  name: Alpha Corpus
  url: https://example.org/alpha
  hf_id: org/alpha
  licence: CC-BY-4.0
  gated: "no"
  origin: human
  stages: [PT, MID]
  status: green
  reason: Open Hindi web text.
  course_ref: transcript L446; widget 11
  languages: [hi, bn]
  sample: {config: hin_Deva, split: train, text_field: text}
- id: beta
  name: Beta Books
  url: https://example.org/beta
  hf_id: null
  licence: LicenseRef-unknown
  gated: "no"
  origin: ocr
  stages: [PT]
  status: hold
  reason: Rights unverified.
  course_ref: null
  languages: []
  sample: null
"""


def make(**changes) -> Source:
    base = Source(
        id="alpha",
        name="Alpha Corpus",
        url="https://example.org/alpha",
        hf_id="org/alpha",
        licence="CC-BY-4.0",
        gated="no",
        origin="human",
        stages=("PT",),
        status="green",
        reason="Open Hindi web text.",
        course_ref=None,
        languages=("hi",),
        sample=None,
    )
    return replace(base, **changes)


@pytest.fixture
def fixture_path(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(FIXTURE, encoding="utf-8")
    return path


def test_load_registry_roundtrip(fixture_path):
    alpha, beta = load_registry(fixture_path)
    assert isinstance(alpha, Source)
    assert alpha.stages == ("PT", "MID")
    assert alpha.languages == ("hi", "bn")
    assert alpha.sample == {"config": "hin_Deva", "split": "train", "text_field": "text"}
    assert beta.hf_id is None
    assert beta.languages == ()
    assert validate([alpha, beta]) == []


@pytest.mark.parametrize(
    "text",
    [
        FIXTURE.replace("  status: green\n", ""),
        FIXTURE.replace("  status: green\n", "  status: green\n  colour: red\n"),
        FIXTURE.replace("stages: [PT, MID]", "stages: PT"),
    ],
    ids=["missing-field", "unknown-field", "stages-not-a-list"],
)
def test_load_registry_rejects_bad_entry_naming_the_id(tmp_path, text):
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="alpha"):
        load_registry(path)


def test_validate_rejects_bad_status():
    errors = validate([make(status="maybe")])
    assert len(errors) == 1
    assert "alpha" in errors[0]


def test_validate_red_has_no_training_stage():
    errors = validate([make(status="red", stages=("PT",))])
    assert len(errors) == 1
    assert "alpha" in errors[0]
    assert validate([make(status="red", stages=("EVAL",))]) == []


def test_validate_unique_ids():
    errors = validate([make(), make()])
    assert len(errors) == 1
    assert "duplicate" in errors[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "../escape"},
        {"gated": False},
        {"origin": "robot"},
        {"stages": ("PT", "TRAIN")},
        {"licence": "CC-BY"},
        {"licence": "LicenseRef-unknown"},
        {"reason": ""},
        {"sample": {"config": "c", "split": "train"}},
        {"sample": {"config": "c", "split": "train", "text_field": "t", "rows": 1}},
        {"hf_id": None, "sample": {"config": "c", "split": "train", "text_field": "t"}},
        {"status": "hold", "sample": {"config": "c", "split": "train", "text_field": "t"}},
    ],
)
def test_validate_rejects(changes):
    assert len(validate([make(**changes)])) == 1


def test_check_cli_reports_ok(fixture_path, capsys):
    assert main(["--check", str(fixture_path)]) == 0
    assert capsys.readouterr().out.strip() == "OK 2 sources, 0 errors"


def test_check_cli_fails_on_errors(tmp_path, capsys):
    path = tmp_path / "sources.yaml"
    path.write_text(FIXTURE.replace("status: hold", "status: maybe"), encoding="utf-8")
    assert main(["--check", str(path)]) == 1
    assert "beta" in capsys.readouterr().out


def test_committed_registry_is_valid():
    assert validate(load_registry(REGISTRY)) == []

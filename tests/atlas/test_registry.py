from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from bda.atlas.registry import COMMIT, Source, load_registry, main, validate

ROOT = Path(__file__).parents[2]
REGISTRY = ROOT / "atlas" / "sources.yaml"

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
  sample: {config: hin_Deva, split: train, text_field: text, revision: 0123456789012345678901234567890123456789}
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
    assert alpha.sample == {"config": "hin_Deva", "split": "train", "text_field": "text", "revision": "0123456789" * 4}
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


SAMPLE = {"config": "c", "split": "train", "text_field": "t", "revision": "a" * 40}


def assert_one_error(source: Source, about: str) -> None:
    errors = validate([source])
    assert len(errors) == 1, errors
    assert about in errors[0]


def test_validate_reports_null_licence():
    assert_one_error(make(licence=None), "licence")


def test_validate_rejects_numeric_id():
    assert_one_error(make(id=123), "123: id")


def test_validate_rejects_sample_list():
    assert_one_error(make(sample=["config", "split", "text_field"]), "mapping")


def test_validate_rejects_sample_null_split():
    assert_one_error(make(sample={**SAMPLE, "split": None}), "split")


@pytest.mark.parametrize(
    "changes",
    [{"text_field": None}, {"split": ["train"]}, {"text_field": ""}, {"config": ["c"]}, {"lang_field": 3}],
)
def test_validate_rejects_bad_sample_values(changes):
    assert_one_error(make(sample={**SAMPLE, **changes}), next(iter(changes)))


def test_validate_allows_null_config():
    assert validate([make(sample={**SAMPLE, "config": None})]) == []


def test_check_cli_reports_bad_types_without_crashing(tmp_path, capsys):
    path = tmp_path / "sources.yaml"
    path.write_text(FIXTURE.replace("licence: CC-BY-4.0", "licence: null").replace("id: beta", "id: 7"), "utf-8")
    assert main(["--check", str(path)]) == 1
    assert "FAIL 2 sources, 2 errors" in capsys.readouterr().out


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


@pytest.mark.parametrize("key", ["lang_configs", "lang_splits"])
@pytest.mark.parametrize(
    ("mapping", "ok"),
    [
        ({"hi": "hin_Deva", "bn": "ben_Beng"}, True),
        (["hin_Deva"], False),
        ({"hi": None}, False),
        ({"hi": ""}, False),
        ({False: "nob_Latn"}, False),  # YAML reads an unquoted ``no`` as False
    ],
)
def test_validate_lang_mappings(key, mapping, ok):
    sample = {**SAMPLE, "config": "hin_Deva", "text_field": "text", key: mapping}
    noun = "config" if key == "lang_configs" else "split"
    errors = validate([make(sample=sample)])
    assert errors == ([] if ok else [f"alpha: sample {key} must map language codes to {noun} names"])


@pytest.mark.parametrize("key", ["lang_configs", "lang_splits"])
def test_validate_rejects_lang_mapping_with_data_files(key):
    sample = {**SAMPLE, "config": None, "data_files": "a.parquet", key: {}}
    assert validate([make(sample=sample)]) == [f"alpha: sample cannot have both data_files and {key}"]


@pytest.mark.parametrize(
    "source_id", ["indiccorp-v2", "sangraha-verified", "sangraha-unverified", "sangraha-synthetic"]
)
def test_sources_split_by_language_have_lang_splits(source_id):
    (source,) = [s for s in load_registry(REGISTRY) if s.id == source_id]
    splits = source.sample["lang_splits"]
    assert splits["hi"] == source.sample["split"]
    assert set(source.languages) - {"en"} <= set(splits)


def test_fineweb_2_has_the_indic_lang_configs():
    (source,) = [s for s in load_registry(REGISTRY) if s.id == "fineweb-2"]
    assert source.sample["lang_configs"] == {
        "hi": "hin_Deva",
        "bn": "ben_Beng",
        "mr": "mar_Deva",
        "te": "tel_Telu",
        "ta": "tam_Taml",
        "gu": "guj_Gujr",
        "ur": "urd_Arab",
        "kn": "kan_Knda",
        "or": "ory_Orya",
        "ml": "mal_Mlym",
        "pa": "pan_Guru",
        "as": "asm_Beng",
    }
    assert "as" in source.languages


def test_validate_sample_revision_must_be_a_commit_sha():
    assert validate([make(sample=SAMPLE)]) == []
    for revision in ("main", None, "a" * 39, "A" * 40):
        assert_one_error(make(sample={**SAMPLE, "revision": revision}), "40-hex")
    assert_one_error(make(sample={k: v for k, v in SAMPLE.items() if k != "revision"}), "revision")


def test_every_committed_sample_block_pins_a_revision():
    sampled = [s for s in load_registry(REGISTRY) if s.sample is not None]
    assert sampled
    assert [s.id for s in sampled if not COMMIT.fullmatch(s.sample.get("revision") or "")] == []


@pytest.mark.parametrize(
    ("source_id", "experiment_file", "section"),
    [("github-code-clean", "experiments/E3/sources.yaml", "code"), ("xlam-60k", "experiments/E3/sources.yaml", "agentic")],
)
def test_datasets_used_by_e3_and_e4_are_in_the_registry(source_id, experiment_file, section):
    used = yaml.safe_load((ROOT / experiment_file).read_text(encoding="utf-8"))[section]
    (source,) = [s for s in load_registry(REGISTRY) if s.id == source_id]
    assert (used["id"], used["hf_id"]) == (source.id, source.hf_id)
    assert source.sample is None
    assert source.status in ("amber", "hold")

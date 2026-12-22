"""Tokenizer registry, FLORES loader and the E2 tables. No network except where marked ``net``."""
import io
import json
import re
import tarfile
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from bda.tokenizer import e2, flores
from bda.tokenizer.registry import TOKENIZERS, load_counter

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"gemma-4", "sarvam-30b", "qwen3.8", "llama-4", "deepseek-v4", "krutrim-2", "brahmic-131k", "o200k"}


def _bos_tokenizer() -> Tokenizer:
    """One token per word, with a Gemma-style post-processor that puts BOS in front."""
    tok = Tokenizer(WordLevel({"[BOS]": 0, "a": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.post_processor = TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 0)])
    return tok


def _file_entry(monkeypatch, tmp_path, tok: Tokenizer) -> str:
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    monkeypatch.setitem(TOKENIZERS, "fixture", {"kind": "file", "path": str(path), "revision": None})
    return str(path)


def test_hf_counts_exclude_specials(monkeypatch, tmp_path):
    path = _file_entry(monkeypatch, tmp_path, _bos_tokenizer())
    assert len(Tokenizer.from_file(path).encode("a").ids) == 2  # the fixture really does add BOS by default
    counter = load_counter("fixture")
    assert counter.name == "fixture"
    assert counter.encode_len("a") == 1


def test_counts_ignore_truncation_and_padding_stored_in_the_file(monkeypatch, tmp_path):
    tok = _bos_tokenizer()
    tok.enable_truncation(max_length=3)
    tok.enable_padding(length=8, pad_id=2, pad_token="[UNK]")
    _file_entry(monkeypatch, tmp_path, tok)
    counter = load_counter("fixture")
    assert counter.encode_len("a") == 1
    assert counter.encode_len("a a a a a") == 5


def test_file_counter_records_the_file_hash_as_revision(monkeypatch, tmp_path):
    _file_entry(monkeypatch, tmp_path, _bos_tokenizer())
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", load_counter("fixture").revision)


def test_registry_entries_have_revision_field():
    assert set(TOKENIZERS) == NAMES
    for name, entry in TOKENIZERS.items():
        assert entry["kind"] in {"hf", "tiktoken", "file"}, name
        assert "revision" in entry, name
        if entry["kind"] == "hf":
            assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"]), f"{name} is not pinned to a commit"


def test_load_counter_names_an_unknown_tokenizer():
    with pytest.raises(ValueError, match="no-such-tokenizer"):
        load_counter("no-such-tokenizer")


def _write_flores(root: Path, lines: dict) -> None:
    for code, (dev, devtest) in lines.items():
        for split, rows in (("dev", dev), ("devtest", devtest)):
            folder = root / "flores200_dataset" / split
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{code}.{split}").write_text("".join(f"{r}\n" for r in rows), encoding="utf-8")


def test_load_flores_joins_dev_and_devtest(tmp_path):
    _write_flores(tmp_path, {"eng_Latn": (["a", "b c"], ["d"]), "hin_Deva": (["क", "ख ग"], ["घ"])})
    assert flores.load_flores(tmp_path, ["eng_Latn", "hin_Deva"]) == {
        "eng_Latn": ["a", "b c", "d"],
        "hin_Deva": ["क", "ख ग", "घ"],
    }


@pytest.mark.parametrize("hindi", [(["क"], ["घ"]), (["क", " "], ["घ"])])
def test_load_flores_rejects_text_that_is_not_parallel(tmp_path, hindi):
    """Parity compares sentence counts, so a missing or blank sentence must stop the run."""
    _write_flores(tmp_path, {"eng_Latn": (["a", "b"], ["d"]), "hin_Deva": hindi})
    with pytest.raises(ValueError, match="hin_Deva"):
        flores.load_flores(tmp_path, ["eng_Latn", "hin_Deva"])


def test_fetch_flores_rejects_a_wrong_hash_before_extracting(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("flores200_dataset/README")
        tar.addfile(info, io.BytesIO(b""))
    (tmp_path / flores.TARBALL).write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="sha256"):
        flores.fetch_flores(tmp_path)
    assert not (tmp_path / "flores200_dataset").exists()


def test_committed_flores_source_matches_the_loader():
    source = json.loads((ROOT / "experiments/E2/flores_source.json").read_text())
    assert (source["url"], source["sha256"]) == (flores.URL, flores.SHA256)


def test_languages_are_the_plan_set():
    assert " ".join(flores.LANGS.values()) == "en hi bn mr te ta gu ur kn or ml pa as"
    assert flores.LANGS["ory_Orya"] == "or" and flores.LANGS["urd_Arab"] == "ur"


def test_reference_check_flags_drift_and_missing_rows():
    rows = [
        {"tokenizer": "t", "short": "en", "fertility": 1.23524},
        {"tokenizer": "t", "short": "hi", "fertility": 1.64296},
    ]
    assert e2.check_reference(rows, {"t": {"en": 1.2352}}) == []
    problems = e2.check_reference(rows, {"t": {"hi": 1.6429, "bn": 2.3295}, "u": {"en": 1.0}})
    assert [(p[0], p[1]) for p in problems] == [("t", "hi"), ("t", "bn"), ("u", "en")]


def test_parity_is_tokens_per_sentence_relative_to_english():
    rows = [
        {"tokenizer": "t", "lang": "eng_Latn", "short": "en", "tokens": 20, "docs": 4, "revision": "r"},
        {"tokenizer": "t", "lang": "hin_Deva", "short": "hi", "tokens": 30, "docs": 4, "revision": "r"},
    ]
    out = e2.parity_rows(rows)
    assert [(r["short"], r["tokens_per_sentence"], r["parity"]) for r in out] == [("en", 5.0, 1.0), ("hi", 7.5, 1.5)]


def test_parity_rejects_a_language_counted_over_different_sentences():
    """A skipped sentence would compare a language with English sentences it does not have."""
    rows = [
        {"tokenizer": "t", "lang": "eng_Latn", "short": "en", "tokens": 20, "docs": 4, "revision": "r"},
        {"tokenizer": "t", "lang": "hin_Deva", "short": "hi", "tokens": 30, "docs": 3, "revision": "r"},
    ]
    with pytest.raises(ValueError, match="hin_Deva"):
        e2.parity_rows(rows)


def test_main_writes_no_csv_when_a_reference_value_misses(monkeypatch, tmp_path, capsys):
    """One token per word, so every language has 1.0 tokens per word."""
    path = tmp_path / "tokenizer.json"
    _bos_tokenizer().save(str(path))
    entry = {"kind": "file", "path": str(path), "revision": None}
    monkeypatch.setitem(TOKENIZERS, "fixture", entry)
    monkeypatch.setattr(e2, "TOKENIZERS", {"fixture": entry})
    monkeypatch.setattr(flores, "fetch_flores", lambda root: 2 * len(flores.LANGS))
    data, exp = tmp_path / "data", tmp_path / "E2"
    _write_flores(data, {code: (["a a"], ["a"]) for code in flores.LANGS})
    exp.mkdir()
    csvs = [exp / "results/fertility.csv", exp / "results/parity.csv"]
    args = ["--check-reference", "--data", str(data), "--exp", str(exp)]

    (exp / "reference.json").write_text(json.dumps({"values": {"fixture": {"en": 1.0, "hi": 1.0001}}}))
    assert e2.main(args) == 1
    assert "MISS fixture hi" in capsys.readouterr().err
    assert not any(p.exists() for p in csvs)

    (exp / "reference.json").write_text(json.dumps({"values": {"fixture": {"en": 1.0, "hi": 1.0}}}))
    assert e2.main(args) == 0  # the same run does write once the values agree
    assert all(p.exists() for p in csvs)


@pytest.mark.net
def test_o200k_counter_has_no_specials_and_a_revision():
    counter = load_counter("o200k")
    assert counter.encode_len("hello world") == 2
    assert counter.encode_len("<|endoftext|>") > 1  # read as ordinary text, not as the special token
    assert counter.revision.startswith("tiktoken-")


@pytest.mark.net
def test_hf_counter_records_the_pinned_commit():
    counter = load_counter("brahmic-131k")
    assert counter.revision == TOKENIZERS["brahmic-131k"]["revision"]

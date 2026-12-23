import huggingface_hub
import pytest

from bda.audit import contam
from bda.audit.contam import NgramIndex, build_index, missing_sets
from bda.tokenizer.flores import LANGS

CANARY = "3f2b9c1e-7d4a-4bbb-8ccc-123456789abc"
SENTENCE = f"the secret canary {CANARY} must never appear in any training corpus we build"


def test_planted_canary_sentence_is_one_hit():
    assert len(SENTENCE.split()) == 13
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="bench-a")
    text = f"Some page text first. {SENTENCE.upper()}, and then more text."
    assert index.hits(text) == 1
    assert index.matched(text) == {"bench-a": 1}
    assert index.hits("the secret canary is gone") == 0


def test_twelve_words_of_it_are_not_a_hit():
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="bench-a")
    assert index.hits(" ".join(SENTENCE.split()[:12])) == 0


def test_code_uses_whitespace_tokens_and_20_grams():
    code = " ".join(f"x{i}=y[{i}]" for i in range(20))  # 20 whitespace tokens
    index = NgramIndex()
    index.add(code, "code", name="bench-code")
    assert index.hits(f"prefix {code} suffix") == 1
    assert index.hits(" ".join(code.split()[:19])) == 0


def test_short_items_are_reported_as_not_indexed():
    index = NgramIndex()
    assert index.add("too short to index", "prose") is False
    assert index.add(SENTENCE, "prose") is True


def test_save_and_load_keep_hits_and_store_no_text(tmp_path):
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="bench-a")
    path = tmp_path / "index.pkl"
    index.save(path)
    assert b"canary" not in path.read_bytes()
    assert NgramIndex.load(path).matched(SENTENCE) == {"bench-a": 1}


def test_unknown_kind():
    with pytest.raises(ValueError, match="poem"):
        NgramIndex().add(SENTENCE, "poem")


def test_a_benchmark_that_cannot_be_loaded_is_recorded_as_not_indexed(tmp_path, monkeypatch):
    class GatedRepoError(Exception):
        pass

    def refuse(*args, **kwargs):
        raise GatedRepoError("token and path must not be recorded")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    monkeypatch.setattr(contam, "BENCHMARKS", {"MBPP": ("org/mbpp", "0" * 40, ["x.parquet"])})
    devtest = tmp_path / "flores200_dataset" / "devtest"
    devtest.mkdir(parents=True)
    for code in LANGS:
        (devtest / f"{code}.devtest").write_text(SENTENCE + "\n", encoding="utf-8")
    index, record = build_index(tmp_path / "cache", tmp_path)
    assert record["MBPP"]["not indexed"] == "GatedRepoError"
    assert index.not_indexed == {"MBPP": "GatedRepoError"}
    assert missing_sets(index) == ["MBPP"]
    index.save(tmp_path / "index.pkl")
    assert NgramIndex.load(tmp_path / "index.pkl").not_indexed == {"MBPP": "GatedRepoError"}


def test_missing_sets_lists_what_an_index_lacks(monkeypatch):
    monkeypatch.setattr(contam, "BENCHMARKS", {"MBPP": None, "HumanEval": None})
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="MBPP")
    index.add(SENTENCE, "prose", name="FLORES-200 devtest")
    assert missing_sets(index) == ["HumanEval"]


def test_build_is_skipped_only_when_every_set_is_there(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(contam, "BENCHMARKS", {})
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="FLORES-200 devtest")
    index.save(tmp_path / "index.pkl")
    monkeypatch.setattr(contam, "build_index", lambda *a: pytest.fail("rebuilt a complete index"))
    contam.main(["--out", str(tmp_path / "index.pkl"), "--if-incomplete"])
    assert "complete" in capsys.readouterr().out

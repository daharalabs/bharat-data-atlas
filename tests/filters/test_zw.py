"""E5's ZWJ/ZWNJ check. Fixture text is written here, never from a dataset."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer

from bda.atlas.registry import Source
from bda.audit.text import normalise
from bda.fetch.sample import read_sample, sample_source
from bda.filters.zw import strip_zw, zw_report
from bda.tokenizer.corpus import MANIFEST, NEWLINE, read_corpus
from bda.tokenizer.e4b import PROXY_RECORD, load_proxy_tokenizer
from bda.tokenizer.train_bpe import train_raw

ZWSP, ZWNJ, ZWJ = "\u200b", "\u200c", "\u200d"
CHILLU = "\u0d05\u0d35\u0d28\u0d4d" + ZWJ  # Malayalam "avan", its chillu written NA + VIRAMA + ZWJ
BARE = "\u0d05\u0d35\u0d28\u0d4d"  # the same without the joiner: a different word
URDU = "\u0645\u06cc" + ZWNJ + "\u0634\u0648\u062f"  # "mi-shawad", the ZWNJ keeps the letters apart


def test_strip_zw_removes_only_200b_to_200d():
    text = "a" + ZWSP + "b" + ZWNJ + "c" + ZWJ + "d\u200ee\u200ff\u2060g"
    assert strip_zw(text) == "abcd\u200ee\u200ff\u2060g"


def _bytes_tokenizer() -> Tokenizer:
    """The 256 bytes and no merges: a text is as many tokens as it has UTF-8 bytes."""
    return train_raw(["a"], 256, 2)


def test_zw_report_counts():
    documents = [f"{CHILLU} {BARE} \u0d35\u0d28\u0d4d\u0d28\u0d41", f"{URDU} \u06c1\u06d2", f"plain{ZWSP} text"]
    chars = sum(map(len, documents))
    report = zw_report(documents, _bytes_tokenizer())
    assert report["docs"] == 3
    assert report["docs_with_zwj_share"] == pytest.approx(1 / 3)
    assert report["docs_with_zwnj_share"] == pytest.approx(1 / 3)
    for key in ("zwj_per_mchar", "zwnj_per_mchar", "zwsp_per_mchar"):
        assert report[key] == pytest.approx(1e6 / chars), key
    assert report["words_with_joiner_share"] == pytest.approx(2 / 7)
    before = sum(len(document.encode()) for document in documents)
    assert report["tokens_before"] == before
    assert report["tokens_after_strip"] == before - 3 * 3  # each of the three characters is 3 bytes
    assert report["words_merged_after_strip"] == 2  # the chillu word and the bare one, now one word


def test_zw_report_of_no_text():
    report = zw_report([], _bytes_tokenizer())
    assert report["docs"] == 0 and report["tokens_before"] == 0 and report["words_merged_after_strip"] == 0
    assert report["docs_with_zwj_share"] == report["zwj_per_mchar"] == report["words_with_joiner_share"] == 0.0


JOINERS = f"{CHILLU} {URDU}\nsecond line {CHILLU}"


def _source(path: Path) -> Source:
    sample = {"config": None, "split": "train", "text_field": "text", "data_files": str(path)}
    return Source(
        id="joiners",
        name="Joiners",
        url="https://example.org",
        hf_id="org/joiners",
        licence="CC0-1.0",
        gated="no",
        origin="human",
        stages=("PT",),
        status="green",
        reason="fixture",
        course_ref=None,
        languages=("ml",),
        sample=sample,
    )


def test_pipeline_keeps_joiners(tmp_path):
    """Review Focus 5: nothing on the way from a source file to a training corpus strips U+200C or U+200D."""
    assert normalise(JOINERS) == JOINERS
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"text": [JOINERS]}), source)
    (sampled,) = read_sample(sample_source(_source(source), tmp_path / "sample"))["text"].to_pylist()
    assert sampled == JOINERS
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "part.txt").write_text(sampled.replace("\n", NEWLINE) + "\n", encoding="utf-8")
    (corpus / MANIFEST).write_text(json.dumps({"parts": ["part"]}), encoding="utf-8")
    assert list(read_corpus(corpus)) == [JOINERS]


def test_proxy_tokenizer_keeps_joiners():
    if not Path(json.loads(PROXY_RECORD.read_text(encoding="utf-8"))["path"]).exists():
        pytest.skip("the proxy tokenizer is not built here (experiments/E4b/run.sh)")
    path, _ = load_proxy_tokenizer()
    tokenizer = Tokenizer.from_file(str(path))
    assert tokenizer.decode(tokenizer.encode(JOINERS, add_special_tokens=False).ids) == JOINERS

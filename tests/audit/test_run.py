import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq

from bda.atlas.registry import Source
from bda.audit.contam import NgramIndex
from bda.audit.run import PLAN_LANGS, _same_settings, audit_sample, plan_pairs

SENTENCE = "one two three four five six seven eight nine ten eleven twelve thirteen"
SOURCE = Source(
    id="alpha", name="Alpha", url="https://example.org", hf_id="org/alpha", licence="CC-BY-4.0", gated="no",
    origin="human", stages=("PT",), status="green", reason="r", course_ref=None, languages=("hi",),
    sample={"config": None, "split": "train", "text_field": "text"},
)
EMAIL = "someone@example.org"


def write_sample(tmp_path, texts, lang="hi"):
    path = tmp_path / "alpha.hi.parquet"
    rows = [{"doc_id": str(i), "text": t, "source_id": "alpha", "lang": lang} for i, t in enumerate(texts)]
    pq.write_table(pa.Table.from_pylist(rows), path)
    manifest = {"sha256": "ab" * 32, "revision": "cd" * 20, "created_utc": "2026-12-23T10:00:00+00:00"}
    path.with_name("alpha.hi.manifest.json").write_text(json.dumps(manifest))
    return path


def test_audit_sample_measures_one_language(tmp_path):
    texts = ["यह पहला वाक्य है और यह अच्छा है", "यह पहला वाक्य है और यह अच्छा है", f"{SENTENCE} {EMAIL}"]
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="bench-a")
    audit = audit_sample(write_sample(tmp_path, texts), SOURCE, index)
    assert audit["lang"] == "hi"
    assert audit["docs"] == 3
    assert audit["chars"] == sum(map(len, texts))
    assert audit["expected_script"] == "Devanagari"
    assert 0 < audit["script_purity"] < 1
    assert audit["exact_dup_rate"] == 1 / 3
    assert audit["near_dup_rate"] == 1 / 3
    assert audit["pii_per_1k_docs"] == {"aadhaar": 0.0, "pan": 0.0, "mobile": 0.0, "email": 1000 / 3}
    assert audit["bench_hits_per_1m_docs"] == 1e6 / 3
    assert audit["bench_docs_per_1m_docs"] == 1e6 / 3
    assert audit["benchmarks_hit"] == ["bench-a"]
    assert audit["clean_chars"] == len(texts[0])  # the duplicate and the contaminated document are out
    assert audit["manifest_sha256"] == "ab" * 32
    assert audit["sample_date"] == "2026-12-23"
    assert EMAIL not in json.dumps(audit)


def test_plan_pairs_takes_the_plan_languages_a_source_can_select():
    by_config = replace(SOURCE, languages=("hi", "ne", "bn"), sample={**SOURCE.sample, "lang_configs": {"hi": "h", "ne": "n", "bn": "b"}})
    assert plan_pairs(by_config) == ["hi", "bn"]  # ne is outside the plan's language set
    assert plan_pairs(SOURCE) == [None]
    by_field = replace(SOURCE, languages=("en", "hi"), sample={**SOURCE.sample, "lang_field": "language"})
    assert plan_pairs(by_field) == ["hi", "en"]
    assert sorted(PLAN_LANGS) == sorted(["as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te", "ur"])


def test_a_sample_from_another_revision_or_cap_is_not_reused(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"max_chars": 10, "revision": "a" * 40}))
    pinned = replace(SOURCE, sample={**SOURCE.sample, "revision": "a" * 40})
    assert _same_settings(manifest, pinned, 10)
    assert not _same_settings(manifest, pinned, 11)
    assert not _same_settings(manifest, replace(SOURCE, sample={**SOURCE.sample, "revision": "b" * 40}), 10)

from dataclasses import replace

import pytest

from bda.atlas.registry import Source
from bda.audit import AUDIT_VERSION
from bda.audit.tables import BEGIN, END, render, write_notes

SOURCE = Source(
    id="alpha", name="Alpha", url="https://example.org", hf_id="org/alpha", licence="CC-BY-4.0", gated="no",
    origin="human", stages=("PT",), status="green", reason="Open text.", course_ref=None, languages=("hi", "bn"),
    sample={"config": None, "split": "train", "text_field": "text", "lang_field": "l"},
)
HELD = replace(SOURCE, id="held", status="hold", reason="Licence unread | unknown.", sample=None)
GATED = replace(SOURCE, id="gated-one", gated="auto", sample=None, reason="Behind a gate.")


def entry(docs, mobile, bench, **extra):
    types = ("aadhaar", "pan", "mobile", "email")
    return {"audit_version": AUDIT_VERSION, "docs": docs, "chars": 1_000_000, "script_purity": 1.0, "exact_dup_rate": 0.0, "near_dup_rate": 0.5,
            "bench_hits_per_1m_docs": bench, "bench_docs_per_1m_docs": bench / 2, "benchmarks_hit": ["MBPP"],
            "pii_per_1k_docs": {t: mobile if t == "mobile" else 0.0 for t in types},
            "pii_per_1m_chars": {t: 0.0 for t in types}, "ttr": 0.5, "unigram_entropy": 1.0, "ttr_words": 100, **extra}


AUDITS = {"alpha": {"languages": {
    "hi": entry(1000, 2.0, 1000.0, reader="datasets text loader (older reader)"),
    "bn": entry(3000, 6.0, 3000.0),
    "mr": {"not sampled": "pending: not reached in this run"},
}}}


def test_rates_are_pooled_by_documents_in_the_ruled_units():
    text = render(AUDITS, [SOURCE, HELD, GATED])
    assert "2 of 3 (source, language) pairs audited, from 1 of 1 sampleable sources" in text
    assert "Bench hits /1M docs" in text and "Mobile /1k docs" in text
    assert "| alpha † | 2 | 4,000 |" in text
    assert "| 2500 | 1250 | MBPP |" in text  # (1000*1000 + 3000*3000) / 4000 hits per 1M docs
    assert "| alpha † | 0.000 | 0.000 | 5.000 | 0.000 |" in text  # (1000*2 + 3000*6) / 4000 per 1k docs
    assert "older reader" in text and "alpha (hi)" in text  # only the pairs drawn with it, not the whole source
    assert "| alpha | mr | pending: not reached in this run |" in text


def test_every_source_without_a_sample_is_listed_with_its_reason():
    text = render(AUDITS, [SOURCE, HELD, GATED])
    assert "| held | hold | no | rights unverified | Licence unread \\| unknown. |" in text
    assert "| gated-one | green | auto | gated, no sample block | Behind a gate. |" in text


def test_benchmarks_missing_from_the_index_are_named():
    audits = {"alpha": {"languages": {"hi": entry(1, 0, 0, benchmarks_not_indexed=["MBPP: not indexed: X"])}}}
    assert "MBPP: not indexed: X" in render(audits, [SOURCE])


def test_write_notes_replaces_only_the_marked_block(tmp_path):
    notes = tmp_path / "NOTES.md"
    notes.write_text(f"before\n{BEGIN}\nold\n{END}\nafter\n", encoding="utf-8")
    write_notes(notes, "new")
    assert notes.read_text(encoding="utf-8") == f"before\n{BEGIN}\n\nnew\n\n{END}\nafter\n"
    notes.write_text("no markers", encoding="utf-8")
    with pytest.raises(ValueError, match="markers"):
        write_notes(notes, "new")


def test_pairs_measured_under_older_definitions_are_marked():
    old = entry(10, 0, 0)
    del old["audit_version"]
    audits = {"alpha": {"languages": {"hi": old, "bn": entry(10, 0, 0)}},
              "sangraha-synthetic": {"languages": {"hi": entry(10, 0, 0)}},
              "wikipedia": {"languages": {"hi": {**old, "ttr": 0.6}}}}
    text = render(audits, [SOURCE])
    assert "| alpha ‡ | 2 |" in text and "| sangraha-synthetic | 1 |" in text
    assert "‡ Older definitions" in text and "alpha (hi)" in text and "wikipedia (hi)" in text
    assert "| hi ‡ | 0.500 | 0.600-0.600 (1) |" in text
    assert "‡" not in render({"alpha": {"languages": {"bn": entry(10, 0, 0)}}}, [SOURCE])

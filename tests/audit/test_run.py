import argparse
import csv
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bda.atlas.cards import render_card
from bda.atlas.registry import Source, hub_sample
from bda.audit import contam, run
from bda.audit.contam import NgramIndex
from bda.audit.run import AUDIT_VERSION, PLAN_LANGS, _index_complete, _same_settings, audit_sample, collate, plan_pairs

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
    manifest = {"sha256": "ab" * 32, "revision": "cd" * 20, "created_utc": "2026-12-23T10:00:00+00:00", "max_chars": 500}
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
    assert audit["max_chars"] == 500
    assert audit["audit_version"] == AUDIT_VERSION
    assert "benchmarks_not_indexed" not in audit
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


def test_audit_sample_surfaces_benchmarks_that_were_not_indexed(tmp_path):
    index = NgramIndex()
    index.not_indexed = {"MBPP": "GatedRepoError"}
    audit = audit_sample(write_sample(tmp_path, ["a b c"]), SOURCE, index)
    assert audit["benchmarks_not_indexed"] == ["MBPP: not indexed: GatedRepoError"]


def test_ttr_window_counts_words_not_whitespace_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "WINDOW", 4)
    # each document is one whitespace token and two words, so two documents fill the window
    audit = audit_sample(write_sample(tmp_path, ["a,b", "c,d", "e,f"]), SOURCE, NgramIndex())
    assert audit["ttr_words"] == 4


TWO = replace(SOURCE, languages=("hi", "bn"), sample={**SOURCE.sample, "lang_configs": {"hi": "h", "bn": "b"}})


def measured(docs, **extra):
    pii = dict.fromkeys(("aadhaar", "pan", "mobile", "email"), 0.0)
    return {"pii_per_1k_docs": pii, "pii_per_1m_chars": pii, "benchmarks_hit": [], "docs": docs, "chars": 10, "clean_chars": 10, "manifest_sha256": "ab" * 32, "revision": "cd" * 20,
            "sample_date": "2026-12-22", **extra}


def work_result(work, stem, docs, files=("data/x.parquet",), **extra):
    (work / "audit").mkdir(parents=True, exist_ok=True)
    (work / "samples").mkdir(exist_ok=True)
    result = {**measured(docs, audit_version=AUDIT_VERSION, max_chars=500), "lang": stem.split(".")[1],
              "expected_script": None, "top_scripts": {}, **extra}
    (work / "audit" / f"{stem}.json").write_text(json.dumps(result))
    manifest = {"sha256": "ab" * 32, "max_chars": 500, "files": list(files)}
    (work / "samples" / f"{stem}.manifest.json").write_text(json.dumps(manifest))


def committed(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    audits = {
        "alpha": {"setup": "old setup", "origin": "human", "status": "green",
                  "languages": {"hi": measured(1), "bn": measured(2)}},
        "gone": {"setup": "s", "origin": "ocr", "status": "green", "languages": {"en": measured(3)}},
    }
    (results / "audits.json").write_text(json.dumps(audits))
    args = argparse.Namespace(results=results, work=tmp_path / "work", max_chars=500, index_complete=True)
    return args, audits


def test_collate_with_an_empty_work_dir_keeps_the_committed_measurements(tmp_path):
    args, before = committed(tmp_path)
    assert collate([TWO], args) == before
    assert json.loads((args.results / "audits.json").read_text()) == before


def test_collate_keeps_a_measurement_when_a_later_attempt_failed(tmp_path):
    args, before = committed(tmp_path)
    (args.work / "failed").mkdir(parents=True)
    (args.work / "failed" / "alpha.hi.json").write_text('{"not sampled": "timed out"}')
    assert collate([TWO], args)["alpha"]["languages"]["hi"] == before["alpha"]["languages"]["hi"]


def test_collate_replaces_only_the_pair_with_a_new_result(tmp_path):
    args, before = committed(tmp_path)
    work_result(args.work, "alpha.bn", 9)
    after = collate([TWO], args)
    assert after["alpha"]["languages"]["bn"]["docs"] == 9
    assert after["alpha"]["languages"]["bn"]["max_chars"] == 500
    assert "reader" not in after["alpha"]["languages"]["bn"]
    assert after["alpha"]["languages"]["hi"] == before["alpha"]["languages"]["hi"]
    assert after["gone"] == before["gone"]
    assert after["alpha"]["setup"] != "old setup"


def test_collate_marks_plain_text_samples_drawn_before_the_reader_was_recorded(tmp_path):
    args, _ = committed(tmp_path)
    work_result(args.work, "alpha.hi", 4, files=("data/hi-1.txt",))
    assert collate([TWO], args)["alpha"]["languages"]["hi"]["reader"] == "datasets text loader (older reader)"


def test_summary_tags_each_row_and_names_the_definitions_it_was_measured_under(tmp_path):
    args, _ = committed(tmp_path)  # measured before results carried a version
    work_result(args.work, "alpha.bn", 9)
    collate([TWO], args)
    with (args.results / "summary.csv").open(encoding="utf-8", newline="") as file:
        rows = {(row["source"], row["lang"]): row for row in csv.DictReader(file)}
    assert {row["tag"] for row in rows.values()} == {"measured"}
    assert rows["alpha", "bn"]["audit_version"] == str(AUDIT_VERSION)
    assert rows["alpha", "hi"]["audit_version"] == "1"


@pytest.mark.parametrize(
    ("record", "redone"),
    [
        ({}, False),
        ({"revision": "b" * 40}, True),
        ({"max_chars": 100}, True),
        ({"audit_version": None}, True),
        ({"benchmarks_not_indexed": ["MBPP: not indexed: X"]}, True),
    ],
)
def test_spawn_skips_a_finished_pair_only_if_its_settings_are_current(tmp_path, monkeypatch, record, redone):
    src = replace(SOURCE, sample={**SOURCE.sample, "revision": "a" * 40})
    args = argparse.Namespace(work=tmp_path, attempts=1, timeout=60, registry="r", index="i", max_chars=500,
                              index_complete=True)
    done = tmp_path / "audit" / "alpha.json"
    done.parent.mkdir(parents=True)
    current = {"revision": "a" * 40, "max_chars": 500, "audit_version": AUDIT_VERSION}
    done.write_text(json.dumps({**current, **record}))
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        done.write_text(json.dumps(current))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run.subprocess, "run", fake)
    run._spawn(src, None, args, time.monotonic() + 60)
    assert bool(calls) is redone
    assert json.loads(done.read_text()) == current


def test_spawn_past_the_deadline_leaves_a_stale_result_in_place(tmp_path):
    args = argparse.Namespace(work=tmp_path, attempts=1, timeout=60, registry="r", index="i", max_chars=500,
                              index_complete=True)
    done = tmp_path / "audit" / "alpha.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    run._spawn(SOURCE, None, args, time.monotonic() - 1)
    assert done.read_text() == "{}"


@pytest.mark.parametrize("status", ["red", "hold"])
def test_collate_takes_origin_and_status_from_every_registry_source(tmp_path, status):
    args, before = committed(tmp_path)
    downgraded = replace(TWO, status=status, origin="ocr", sample=None)
    after = collate([downgraded], args)["alpha"]
    assert (after["status"], after["origin"]) == (status, "ocr")
    assert after["languages"] == before["alpha"]["languages"]  # the measurements stay
    assert after["setup"] == "old setup"


@pytest.mark.parametrize(
    "stale",
    [{"audit_version": None}, {"revision": "e" * 40}, {"max_chars": 9}, {"benchmarks_not_indexed": ["MBPP"]}],
)
def test_collate_does_not_replace_a_measurement_with_a_stale_result(tmp_path, stale):
    args, before = committed(tmp_path)
    work_result(args.work, "alpha.bn", 9, **stale)
    pinned = replace(TWO, sample={**TWO.sample, "revision": "cd" * 20})
    assert collate([pinned], args)["alpha"]["languages"]["bn"] == before["alpha"]["languages"]["bn"]


def test_collate_takes_a_stale_result_when_there_is_no_measurement(tmp_path):
    args, _ = committed(tmp_path)
    (args.results / "audits.json").unlink()
    work_result(args.work, "alpha.bn", 9, audit_version=None)
    assert collate([TWO], args)["alpha"]["languages"]["bn"]["docs"] == 9


def test_a_result_from_an_incomplete_index_stands_only_while_the_index_is_incomplete(tmp_path):
    done = tmp_path / "alpha.json"
    done.write_text(json.dumps({"max_chars": 5, "audit_version": AUDIT_VERSION, "benchmarks_not_indexed": ["MBPP"]}))
    assert run._is_current(done, SOURCE, 5, index_complete=False)
    assert not run._is_current(done, SOURCE, 5, index_complete=True)


def test_index_complete_needs_every_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(contam, "BENCHMARKS", {"MBPP": None})
    path = tmp_path / "index.pkl"
    assert not _index_complete(path)
    index = NgramIndex()
    index.add(SENTENCE, "prose", name="FLORES-200 devtest")
    index.save(path)
    assert not _index_complete(path)
    index.add(SENTENCE, "prose", name="MBPP")
    index.save(path)
    assert _index_complete(path)


def test_a_pair_whose_re_audit_failed_stays_marked_on_its_card(tmp_path):
    args, _ = committed(tmp_path)  # measured before results carried a version
    (args.work / "failed").mkdir(parents=True)
    (args.work / "failed" / "alpha.hi.json").write_text('{"not sampled": "timed out"}')
    work_result(args.work, "alpha.bn", 9)
    card = render_card(TWO, collate([TWO], args)["alpha"])
    assert "Older definitions (hi):" in card


def test_plan_pairs_goes_language_by_language_over_templated_files():
    templated = replace(SOURCE, languages=("hi", "bn", "ne"), sample={"data_files": "data/{lang}/x.jsonl.gz"})
    assert plan_pairs(templated) == ["hi", "bn"]


@pytest.mark.parametrize("fetch", ["hplt", "pmindia"])
def test_sources_with_their_own_fetcher_are_not_planned(fetch):
    own = replace(SOURCE, hf_id=None, sample={"fetch": fetch, "data_files": "https://x/{lang}", "lang_codes": {}})
    assert not hub_sample(own)
    assert hub_sample(SOURCE) and hub_sample(replace(SOURCE, sample={**SOURCE.sample, "fetch": "hf_files"}))
    assert not hub_sample(replace(SOURCE, sample=None))


@pytest.mark.parametrize(("block", "passed"), [({}, 1_000), ({"shuffle_buffer": 5_000}, 5_000)])
def test_run_one_takes_the_sample_blocks_shuffle_buffer(tmp_path, monkeypatch, block, passed):
    """``sansad-debates`` has a buffer of its own in the audit; a block's ``shuffle_buffer`` goes before it."""
    src = replace(SOURCE, id="sansad-debates", sample={**SOURCE.sample, **block})
    seen = []

    def stop(source, out_dir, **kwargs):
        seen.append(kwargs["shuffle_buffer"])
        raise OSError("stop here")

    monkeypatch.setattr(run, "sample_source", stop)
    args = argparse.Namespace(work=tmp_path, max_chars=500, index=tmp_path / "index")
    with pytest.raises(OSError, match="stop here"):
        run.run_one(src, None, args)
    assert seen == [passed]


def test_run_one_redraws_a_sample_taken_with_another_shuffle_buffer(tmp_path, monkeypatch):
    src = replace(SOURCE, sample={**SOURCE.sample, "shuffle_buffer": 5_000})
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "alpha.parquet").write_bytes(b"old")
    (samples / "alpha.manifest.json").write_text(json.dumps({"max_chars": 500, "shuffle_buffer": 100}))

    def stop(source, out_dir, **kwargs):
        raise OSError("drawn again")

    monkeypatch.setattr(run, "sample_source", stop)
    args = argparse.Namespace(work=tmp_path, max_chars=500, index=tmp_path / "index")
    with pytest.raises(OSError, match="drawn again"):
        run.run_one(src, None, args)

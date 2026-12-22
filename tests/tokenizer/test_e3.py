"""E3: one fertility row per domain, the code selection, the sample cache, the reference check and the eval rows."""
import json

import pytest

from bda.tokenizer import e3, units
from bda.tokenizer.fertility import Counter

REV, OTHER_REV = "a" * 40, "b" * 40


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    """A failing fetch is retried at once."""
    monkeypatch.setattr(e3.time, "sleep", lambda _: None)


def chars_counter(name: str = "chars") -> e3.ResolvedCounter:
    """One token per three characters, so that fertility is easy to predict."""
    return e3.ResolvedCounter(name, lambda s: (len(s) + 2) // 3, "r1")


DOMAINS = {
    "code": (["def add(a, b):\n    return a + b\n", "x = [1, 2]\n", "import os\n"], "code", "python"),
    "math": ([r"Let $x^2 = 4$.", r"$\frac{a}{b}$", "So 2 + 2 = 4."], "latex", None),
    "science": (["The cell divides.", "Mass is conserved.", "We report results."], "word", None),
    "agentic-query": (["Weather in Pune?", "Book a cab.", "List my files."], "word", None),
    "agentic-calls": (['[{"name": "f", "arguments": {}}]', '[{"a": 1}]', '{"b": [true]}'], "json", None),
}


@pytest.mark.parametrize("domain", DOMAINS)
def test_e3_rows_shape(domain):
    docs, kind, lexer = DOMAINS[domain]
    row = e3.run_domain(chars_counter(), docs, kind, lexer)
    assert row["fertility"] > 0
    assert row["tokens_per_char"] > 0
    assert row["fertility"] == row["tokens"] / row["units"]
    assert (row["tokenizer"], row["revision"], row["unit"], row["lexer"]) == ("chars", "r1", kind, lexer or "")
    assert (row["docs"], row["skipped"], row["tag"]) == (3, 0, "measured")


def test_pool_sums_tokens_and_units_instead_of_averaging_ratios():
    base = {"tokenizer": "t", "revision": "r", "unit": "code", "lexer": "python", "skipped": 0, "tag": "measured"}
    a = {**base, "tokens": 10, "units": 10, "docs": 1, "chars": 20, "fertility": 1.0, "tokens_per_char": 0.5}
    b = {**base, "tokens": 90, "units": 30, "docs": 2, "chars": 180, "fertility": 3.0, "tokens_per_char": 0.5}
    pooled = e3.pool([a, b])
    assert (pooled["tokens"], pooled["units"], pooled["docs"], pooled["chars"]) == (100, 40, 3, 200)
    assert pooled["fertility"] == 2.5
    assert pooled["tokens_per_char"] == 0.5
    assert pooled["lexer"] == "per language"


def code_row(language, licence, code, repo="o/r", path="src/a.x"):
    return {"language": language, "license": licence, "code": code, "repo_name": repo, "path": path}


def test_add_code_candidates_keeps_permissive_wanted_and_new_files():
    pools, seen = {"Python": [], "GO": []}, set()
    rows = [
        code_row("Python", "mit", "a = 1"),
        code_row("Python", "gpl-3.0", "b = 2"),  # not permissive
        code_row("Ruby", "mit", "c = 3"),  # not wanted
        code_row("GO", "apache-2.0", "   \n"),  # blank
        code_row("GO", "apache-2.0", "package main"),
        code_row("Python", "mit", "a = 1", repo="o/fork"),  # the same file again
    ]
    e3.add_code_candidates(pools, seen, rows, {"mit", "apache-2.0"})
    assert [r["code"] for r in pools["Python"]] == ["a = 1"]
    assert [r["code"] for r in pools["GO"]] == ["package main"]


@pytest.mark.parametrize("head", ["<?xml version='1.0'?>", "\ufeff<?xml?>", "\n<!DOCTYPE TS>", "<TS version='2.1'>"])
def test_add_code_candidates_skips_markup_filed_as_code(head):
    """GitHub files Qt translation XML (.ts) under TypeScript."""
    pools = {"TypeScript": []}
    rows = [code_row("TypeScript", "mit", head + "\n<context/>"), code_row("TypeScript", "mit", "let a: number = 1")]
    e3.add_code_candidates(pools, set(), rows, {"mit"})
    assert [r["code"] for r in pools["TypeScript"]] == ["let a: number = 1"]


def test_strip_comments_keeps_code_and_preprocessor_lines():
    text = '#include <x.h>\n// about f\nint f() { return 1; } /* one */\n'
    out = e3.strip_comments(text, "cpp")
    assert "about f" not in out and "one" not in out
    assert "#include <x.h>" in out and "return 1;" in out


def test_comment_share_counts_non_space_characters():
    """"#ab" is 3 of the 6 non-space characters in "x=1 #ab"."""
    assert e3.comment_share(["x=1 #ab"], "python") == pytest.approx(0.5)


def test_join_fields():
    rows = [{"tools": "[1]", "answers": "[2]"}]
    assert e3.join_fields(rows, ["tools", "answers"], "\n") == ["[1]\n[2]"]


def test_check_reference_reports_misses_and_unmeasured_values():
    rows = [{"tokenizer": "o200k", "domain": "eval", "part": "mbpp", "tokens_per_char": 0.31694}]
    assert e3.check_reference(rows, {"o200k": {"mbpp": 0.3169}}) == []
    assert e3.check_reference(rows, {"o200k": {"mbpp": 0.3180, "humaneval": 0.29}}) == [
        ("o200k", "mbpp", 0.31694, 0.3180),
        ("o200k", "humaneval", None, 0.29),
    ]


def test_with_retries_retries_then_raises(monkeypatch):
    monkeypatch.setattr(e3.time, "sleep", lambda _: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("network")
        return "ok"

    assert e3.with_retries(flaky, "thing") == "ok"
    with pytest.raises(RuntimeError, match="thing"):
        e3.with_retries(lambda: (_ for _ in ()).throw(OSError("down")), "thing")


def test_counter_is_a_fertility_counter():
    assert isinstance(chars_counter(), Counter)


GOOD = "def add(a, b):\n    return a + b\n"


@pytest.mark.parametrize(
    ("code", "path", "problem"),
    [
        (GOOD, "src/a.py", None),
        ("x = 1\n" + "y" * 1001, "a.py", "max_line_length"),
        ("\n".join(["z" * 150] * 3), "a.py", "mean_line_length"),
        ("a = [[[[]]]] ; {} !!\n" * 3, "a.py", "alnum_fraction"),
        ("# Code generated by protoc.\n" + GOOD, "a.py", "generated_or_minified"),
        ("// DO NOT EDIT\n" + GOOD, "a.go", "generated_or_minified"),
        ("/* Auto-Generated file */\n" + GOOD, "a.js", "generated_or_minified"),
        ("// @generated\n" + GOOD, "a.js", "generated_or_minified"),
        ("//# sourceMappingURL=a.js.map\n" + GOOD, "a.js", "generated_or_minified"),
        (GOOD, "dist/jquery.min.js", "generated_or_minified"),
        (GOOD + "one = 1\n" * 4 + "# generated by hand, line 7\n", "a.py", None),  # only the first 5 lines count
        ("<?xml version='1.0'?>\n<a/>", "a.ts", "markup"),
    ],
)
def test_quality_problem(code, path, problem):
    assert e3.quality_problem(code, path) == problem


def test_dropped_files_are_counted_by_reason_and_do_not_count_towards_the_quota():
    pools, dropped = {"Python": []}, {"Python": e3.collections.Counter()}
    rows = [code_row("Python", "mit", "# do not edit\nx = 1"), code_row("Python", "mit", "y" * 1001),
            code_row("Python", "mit", GOOD)]
    e3.add_code_candidates(pools, set(), rows, {"mit"}, dropped)
    assert [r["code"] for r in pools["Python"]] == [GOOD]
    assert dropped["Python"] == {"generated_or_minified": 1, "max_line_length": 1}


def test_without_largest_drops_the_longest_texts_and_keeps_the_order():
    assert e3.without_largest(["aaa", "a", "aaaaa", "aa"], 2) == ["a", "aa"]


def code_cfg(**changes):
    return {"id": "gh", "hf_id": "org/code", "revision": REV, "split": "train", "field": "code", "unit": "code",
            "docs_per_language": 2, "max_row_groups": 10, "licences_kept": ["mit"],
            "languages": {"python": {"name": "Python", "lexer": "python"}}, **changes}


def fake_code_repo(monkeypatch, rows_per_file):
    """Stand in for the Hub: ``train`` files with ``rows_per_file`` each. Returns the list of files read."""
    read = []

    class Api:
        def list_repo_files(self, repo, **kwargs):
            return ["README.md", "data/valid-0.parquet", *(f"data/train-{i}.parquet" for i in range(4))]

    def row_group(repo, revision, file, seed, field):
        read.append(file)
        return [code_row("Python", "mit", f"x = {len(read)}{i}\n") for i in range(rows_per_file)]

    monkeypatch.setattr(e3, "HfApi", Api)
    monkeypatch.setattr(e3, "_row_group", row_group)
    return read


@pytest.mark.parametrize("change", [{"split": "valid"}, {"field": "content"}, {"config": "other"},
                                    {"data_files": "x/*"}, {"revision": OTHER_REV}])
def test_code_cache_is_redrawn_when_the_selection_changes(tmp_path, monkeypatch, change):
    read = fake_code_repo(monkeypatch, 3)
    e3.fetch_code(code_cfg(), tmp_path, 1)
    first = len(read)
    e3.fetch_code(code_cfg(), tmp_path, 1)
    assert len(read) == first  # same settings: nothing is read again
    e3.fetch_code(code_cfg(**change), tmp_path, 1)
    assert len(read) > first


def test_code_keeps_drawing_until_every_language_has_enough(tmp_path, monkeypatch):
    read = fake_code_repo(monkeypatch, 1)
    texts, record = e3.fetch_code(code_cfg(docs_per_language=3), tmp_path, 1)["python"]
    assert len(read) == 3 and len(texts) == 3
    assert (record["shortfall"], record["dropped"], record["candidates"]) == (0, {}, 3)
    filters = record["filters"]
    assert (filters["max_line_length"], filters["max_bytes"]) == (1000, 100_000)
    assert "node_modules" in filters["vendored_dirs"] and "webpackBootstrap" in filters["bundle_signatures"]
    assert 0 < record["top10_char_share"] <= 1


def test_code_shortfall_is_warned_and_recorded(tmp_path, monkeypatch):
    fake_code_repo(monkeypatch, 1)
    with pytest.warns(UserWarning, match="Python: 4 of 9"):
        texts, record = e3.fetch_code(code_cfg(docs_per_language=9), tmp_path, 1)["python"]
    assert len(texts) == 4 and record["shortfall"] == 5


@pytest.mark.parametrize("change", [{"split": "valid"}, {"field": "content"}, {"config": "other"},
                                    {"data_files": "v3/*.json.gz"}])
def test_stream_cache_is_redrawn_when_the_selection_changes(tmp_path, monkeypatch, change):
    calls = []

    def sample_source(src, out_dir, *, seed, max_docs):
        calls.append(src.sample)
        record = {"hf_id": src.hf_id, "revision": src.sample["revision"], "seed": seed, "max_docs": max_docs}
        e3._save(out_dir / f"{src.id}.parquet", e3._documents(["one two"], src.id), record)

    monkeypatch.setattr(e3, "sample_source", sample_source)
    cfg = {"id": "s", "name": "S", "url": "u", "hf_id": "org/s", "revision": REV, "licence": "MIT", "gated": "no",
           "origin": "human", "reason": "r", "config": None, "split": "train", "field": "text", "docs": 1,
           "data_files": "v2/*.json.gz"}
    e3.fetch_stream(cfg, tmp_path, 1)
    texts, record = e3.fetch_stream(cfg, tmp_path, 1)
    assert len(calls) == 1 and texts == ["one two"] and record["docs_under_3000_chars"] == 1
    e3.fetch_stream({**cfg, **change}, tmp_path, 1)
    assert len(calls) == 2


def test_agentic_cache_is_redrawn_when_the_fields_change(tmp_path, monkeypatch):
    source = tmp_path / "rows.json"
    source.write_text(json.dumps([{"query": "q one", "tools": "[1]", "answers": "[2]"}]))
    calls = []
    monkeypatch.setattr(e3, "hf_hub_download", lambda *a, **k: calls.append(1) or str(source))
    cfg = {"id": "x", "hf_id": "org/x", "revision": REV, "file": "rows.json", "docs": 1,
           "parts": {"calls": {"fields": ["tools"], "unit": "json"}}}
    assert e3.fetch_agentic(cfg, tmp_path / "out", 1)["calls"][0] == ["[1]"]
    e3.fetch_agentic(cfg, tmp_path / "out", 1)
    assert len(calls) == 1
    cfg["parts"]["calls"]["fields"] = ["tools", "answers"]
    assert e3.fetch_agentic(cfg, tmp_path / "out", 1)["calls"][0] == ["[1]\n[2]"]
    assert len(calls) == 2


def test_every_revision_must_be_a_commit_sha():
    cfg = {"code": {"revision": REV}, "math": {"revision": REV}, "science": {"revision": REV},
           "agentic": {"revision": REV}, "eval": {"mbpp": {"revision": "main"}}}
    with pytest.raises(ValueError, match="main"):
        e3.check_revisions(cfg)
    cfg["eval"]["mbpp"]["revision"] = OTHER_REV
    e3.check_revisions(cfg)


def test_strip_comments_and_comment_share_reuse_one_lexer_per_name_and_options(monkeypatch):
    made = []
    real = units.get_lexer_by_name
    monkeypatch.setattr(units, "get_lexer_by_name", lambda name, **kw: made.append((name, kw)) or real(name, **kw))
    units.cached_lexer.cache_clear()
    for _ in range(3):
        e3.strip_comments("x = 1  # one", "python")
        e3.comment_share(["x = 1"], "python")
    assert made == [("python", {"stripnl": False, "ensurenl": False}), ("python", {})]
    units.cached_lexer.cache_clear()


def test_unit_examples_are_measured_rows():
    rows = e3.unit_examples(chars_counter())
    assert {r["tag"] for r in rows} == {"measured"}
    spellings = [r for r in rows if r["example"] == "spacing"]
    assert [r["words"] for r in spellings] == [1, 9]
    assert [r["lexemes"] for r in spellings] == [11, 11]


WEBPACK = "/******/ (function(modules) { // webpackBootstrap\n"


@pytest.mark.parametrize(
    ("code", "path", "problem"),
    [
        ("x = 1  # pad pad pad\n" * 5000, "a.py", "too_large"),
        ("é = 'abc'\n" * 9100, "a.py", "too_large"),  # bytes, not characters
        (GOOD, "web/dist/app.js", "vendored_path"),
        (GOOD, "build/x.py", "vendored_path"),
        (GOOD, "a/Vendor/x.go", "vendored_path"),
        (GOOD, "node_modules/p/index.js", "vendored_path"),
        (GOOD, "third_party/x.cpp", "vendored_path"),
        (GOOD, "src/builder/dist.py", None),  # whole directory names only
        (WEBPACK + GOOD, "a.js", "bundle_signature"),
        ("var x = __webpack_require__(1);\n", "a.js", "bundle_signature"),
        ("require=(function e(t,n,r){return n})\n", "a.js", "bundle_signature"),
        ("(function(f){if(typeof exports===\"object\"){}})\n", "a.js", "bundle_signature"),
        ("(function e(t,n,r){var a=typeof require==\"function\"&&require;})\n", "a.js", "bundle_signature"),
        ("// map of requireuires is short require name\n(function outer (modules) {})\n", "a.js",
         "bundle_signature"),
        ("!function(e){var t={};function n(r){return t[r].exports}}([function(e,t){}])\n", "a.js",
         "bundle_signature"),
        ("!function(e){e.answer = 42}(window)\n", "a.js", None),  # no module map follows
        ("/*! lib v1 | MIT */\n" + "define(\"m\", [], f);\n" * 6, "lib.js", "bundle_signature"),
        ("/*! lib v1 | MIT */\n" + "define(\"m\", [], f);\n" * 5, "lib.js", None),
        ("/*! lib v1 | MIT */\n" + "  require(\"m\");\n" * 9, "lib.js", None),  # indented: not top level
        ("/*! lib v1 | MIT */\n" + "require('m');\n" * 9, "lib.ts", None),  # .js only
        (GOOD + "padding = 1\n" * 300 + "# webpackBootstrap\n", "a.py", None),  # only the first 2 KB
    ],
)
def test_bundled_vendored_and_large_files_are_left_out(code, path, problem):
    assert e3.quality_problem(code, path) == problem

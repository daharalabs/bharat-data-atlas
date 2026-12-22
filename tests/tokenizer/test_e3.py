"""E3: one fertility row per domain, the code selection, the reference check and the measured-only eval rows."""
import pytest

from bda.tokenizer import e3
from bda.tokenizer.fertility import Counter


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


def code_row(language, licence, code, repo="o/r"):
    return {"language": language, "license": licence, "code": code, "repo_name": repo}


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

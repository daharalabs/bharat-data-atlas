import json
import re
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from bda.tokenizer import e4, flores
from bda.tokenizer.corpus import MANIFEST, NEWLINE, read_corpus
from bda.tokenizer.e4 import (
    decide,
    decide_vocab,
    digit_bound,
    embedding_share,
    held_out,
    mixture_frequencies,
    rule_variants,
    slice_corpus,
    token_counts,
    undertrained,
    undertrained_share,
)


def write_corpus(folder, parts: dict[str, list[str]]):
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, docs in parts.items():
        lines = [doc.replace("\n", NEWLINE) for doc in docs]
        (folder / f"{name}.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
        records[name] = {"chars": sum(map(len, lines)), "docs": len(lines)}
    (folder / MANIFEST).write_text(json.dumps({"alpha": 0.5, "parts": records}), encoding="utf-8")
    return folder


def test_slice_corpus_takes_the_same_prefix_share_of_every_part(tmp_path):
    full = write_corpus(tmp_path / "full", {"hi": ["कख\nग"] * 10, "en": ["abcdefgh"] * 20})
    sliced = slice_corpus(full, 0.5, tmp_path / "half")
    assert list(read_corpus(sliced)) == ["कख\nग"] * 5 + ["abcdefgh"] * 10
    record = json.loads((sliced / MANIFEST).read_text(encoding="utf-8"))
    assert record["fraction"] == 0.5 and record["alpha"] == 0.5
    assert record["parts"]["hi"]["docs"] == 5 and record["parts"]["en"]["chars"] == 80
    assert record["chars"] == 5 * 4 + 80
    assert (full / "en.txt").read_text(encoding="utf-8").count("\n") == 20  # the full corpus is untouched


def table(*rows):
    """Sweep rows from (vocab, alpha, mean fertility, parity of hi, parity of or, undertrained, code, math)."""
    keys = ("vocab", "alpha", "mean_indic_fertility", "parity_hi", "parity_or", "undertrained_share", "code_tpu",
            "math_tpu")
    out = pd.DataFrame([dict(zip(keys, row, strict=True)) for row in rows])
    out["mean_indic_parity"] = (out["parity_hi"] + out["parity_or"]) / 2
    return out.assign(o200k_code_tpu=1.5, o200k_math_tpu=1.0)


def test_decide_vocab_picks_smallest_passing():
    rows = table(
        (65536, 0.3, 3.0, 1.6, 1.9, 0.00, 1.5, 1.0),  # parity fails and the next size still helps
        (98304, 0.3, 2.5, 1.2, 1.3, 0.00, 1.5, 1.0),  # one language over parity
        (131072, 0.3, 2.2, 1.2, 1.25, 0.06, 1.5, 1.0),  # parity passes, too many under-trained ids
        (163840, 0.3, 2.1, 1.2, 1.2, 0.05, 1.54, 1.0),  # code is 2.7% over o200k
        (196608, 0.3, 2.0, 1.2, 1.2, 0.05, 1.53, 1.02),  # passes
        (229376, 0.3, 1.9, 1.1, 1.1, 0.01, 1.5, 1.0),
        (196608, 0.5, 2.0, 1.1, 1.1, 0.04, 1.4, 0.9),  # passes, with a better mean parity
        (196608, 0.7, 2.0, 1.0, 1.0, 0.04, 1.6, 0.9),  # best parity, but fails on code
    )
    decision = decide_vocab(rows)
    assert (decision["vocab"], decision["alpha"]) == (196608, 0.5)
    assert any(reason.startswith("163840") and "code" in reason for reason in decision["reasons"])


def test_decide_vocab_accepts_the_knee_without_parity():
    rows = table(
        (65536, 0.5, 2.50, 1.6, 3.0, 0.0, 1.5, 1.0),
        (98304, 0.5, 2.20, 1.5, 2.9, 0.0, 1.5, 1.0),  # the next size gains 0.9%
        (131072, 0.5, 2.18, 1.5, 2.9, 0.0, 1.5, 1.0),
    )
    decision = decide_vocab(rows)
    assert (decision["vocab"], decision["alpha"]) == (98304, 0.5)
    assert any("0.91%" in reason for reason in decision["reasons"])


def test_decide_vocab_reports_when_nothing_passes():
    rows = table(
        (65536, 0.5, 2.5, 1.6, 3.0, 0.0, 1.5, 1.0),
        (98304, 0.5, 2.2, 1.5, 2.9, 0.0, 1.5, 1.0),  # the largest size has no next one, so no knee
    )
    decision = decide_vocab(rows)
    assert decision["vocab"] is None and decision["alpha"] is None
    assert [reason.split()[0] for reason in decision["reasons"][:2]] == ["65536", "98304"]


def test_embedding_share_40b():
    assert embedding_share(262144, 6144, 40e9) == pytest.approx(0.0805, abs=5e-5)
    assert embedding_share(262144, 6144, 40e9, tied=True) == pytest.approx(0.0403, abs=5e-5)


def toy_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.WordLevel({"a": 0, "b": 1, "c": 2, "[UNK]": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<s>"])
    return tokenizer


def test_undertrained_share_toy():
    # a: 6/8 of the sample, 75 of 100 budget tokens. b: 25. c and [UNK]: never seen. <s> is special, so not counted.
    texts = ["a a a", "a a a b", "b"]
    assert undertrained_share(toy_tokenizer(), texts, budget_tokens=100, min_count=30) == 0.75
    assert undertrained_share(toy_tokenizer(), texts, budget_tokens=100, min_count=20) == 0.5


def test_token_counts_covers_every_id():
    assert token_counts(toy_tokenizer(), iter(["a b", "a"]), batch=1).tolist() == [2, 1, 0, 0, 0]


def test_mixture_frequencies_weighs_parts_by_their_share_of_characters():
    counts = {"x": np.array([10, 0]), "y": np.array([0, 40])}
    # x: 10 tokens in 10 characters, 3/4 of the mix. y: 40 tokens in 20 characters, 1/4 of the mix.
    freq = mixture_frequencies(counts, chars={"x": 10, "y": 20}, shares={"x": 0.75, "y": 0.25})
    assert freq.tolist() == pytest.approx([0.6, 0.4])


def test_held_out_is_what_follows_the_training_prefix(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    (pool / "hi.txt").write_text("one\ntwo\u2028lines\nthree\nfour\n", encoding="utf-8", newline="\n")
    assert list(held_out(pool / "hi.txt", skip=2)) == ["three", "four"]
    assert list(held_out(pool / "hi.txt", skip=1, max_chars=14)) == ["two\nlines", "three"]


def test_undertrained_weighs_the_parts_and_takes_every_other_document_for_the_half_sample():
    documents = {"x": ["a", "a", "b", "c"], "y": ["a", "a"]}
    out = undertrained(toy_tokenizer(), documents, chars={"x": 4, "y": 2}, shares={"x": 0.5, "y": 0.5})
    # [UNK] is never seen. The half sample is the documents 0, 2, ... of each part, so it misses c as well.
    assert out == {"undertrained_share": 0.25, "undertrained_share_half_sample": 0.5, "zero_share": 0.25,
                   "held_out_tokens": 6}


def test_undertrained_applies_the_parts_weights_and_the_budgets_threshold(monkeypatch):
    monkeypatch.setattr(e4, "MIN_COUNT", 1e12)  # of a 10e12-token budget: a frequency under 0.1 is under-trained
    documents = {"x": ["a", "a", "b", "c"], "y": ["a", "a"]}
    out = undertrained(toy_tokenizer(), documents, chars={"x": 4, "y": 2}, shares={"x": 0.1, "y": 0.9})
    # a is 0.95 of the mix, b and c are 0.025 each although seen. Unweighted they would be 0.125, and pass.
    assert out["undertrained_share"] == 0.75 and out["undertrained_share_half_sample"] == 0.75
    assert out["zero_share"] == 0.25


def decide_args(tmp_path, trained, monkeypatch, rows):
    """An experiment folder with a sweep table and a small trained tokenizer in place of the 327,680 one."""
    monkeypatch.setattr(e4, "VOCABS", (1024, 2048))
    monkeypatch.setattr(e4, "PROXY_VOCAB", 1024)
    results = tmp_path / "exp" / "results"
    results.mkdir(parents=True)
    rows.assign(chosen=0).to_csv(results / "sweep.csv", index=False)
    (results / "references.csv").write_text("tokenizer,vocab,mean_indic_fertility\no200k,2048,3.0\n", encoding="utf-8")
    for alpha in rows["alpha"].unique():
        folder = tmp_path / "data" / "tok" / f"alpha{alpha}"
        folder.mkdir(parents=True)
        marked = trained(2048).read_text(encoding="utf-8").replace("<|reserved_0|>", f"<|alpha {alpha}|>")
        (folder / "tokenizer_2048.json").write_text(marked, encoding="utf-8")  # so a proxy shows its alpha
    return Namespace(exp=tmp_path / "exp", data=tmp_path / "data", figures=tmp_path / "figures")


def read_decision(args):
    return json.loads((args.exp / "results" / "decision.json").read_text(encoding="utf-8"))


def assert_proxy_cut_from(args, alpha):
    proxy = (args.exp / "results" / "proxy_64k_tokenizer.json").read_text(encoding="utf-8")
    assert re.findall(r"<\|alpha [0-9.]+\|>", proxy) == [f"<|alpha {alpha}|>"]


def test_decide_marks_the_chosen_row_and_cuts_the_proxy_from_its_alpha(tmp_path, trained, monkeypatch):
    rows = table((1024, 0.3, 2.5, 1.6, 1.9, 0.0, 1.5, 1.0), (2048, 0.3, 2.0, 1.2, 1.2, 0.0, 1.5, 1.0),
                 (2048, 0.5, 2.0, 1.1, 1.1, 0.0, 1.5, 1.0))
    args = decide_args(tmp_path, trained, monkeypatch, rows)
    decide(args)
    decision = read_decision(args)
    assert (decision["vocab"], decision["alpha"]) == (2048, 0.5)
    assert decision["proxy"]["alpha"] == 0.5 and decision["proxy"]["alpha_is_fallback"] is False
    assert pd.read_csv(args.exp / "results" / "sweep.csv")["chosen"].tolist() == [0, 0, 1]
    assert_proxy_cut_from(args, 0.5)
    assert (args.figures / "e4_knee_light.svg").exists()


def test_decide_marks_the_proxy_alpha_as_a_fallback_and_takes_the_rule_from_decide_vocab(tmp_path, trained,
                                                                                        monkeypatch):
    rows = table((2048, 0.3, 2.0, 1.4, 1.4, 0.0, 1.5, 1.0), (2048, 0.5, 2.0, 1.3, 1.3, 0.0, 1.5, 1.0))
    args = decide_args(tmp_path, trained, monkeypatch, rows)
    decide(args)
    decision = read_decision(args)
    assert decision["vocab"] is None and decision["alpha"] is None
    assert decision["proxy"]["alpha"] == 0.5 and decision["proxy"]["alpha_is_fallback"] is True
    assert "best mean Indic parity at 2048" in decision["proxy"]["alpha_basis"]
    assert_proxy_cut_from(args, 0.5)
    assert decision["rule"]["parity_max"] == 1.25 and decision["rule"]["code_slack"] == 0.02

    monkeypatch.setitem(decide_vocab.__kwdefaults__, "parity_max", 1.35)  # one place holds the rule's limits
    decide(args)
    decision = read_decision(args)
    assert decision["rule"]["parity_max"] == 1.35 and (decision["vocab"], decision["alpha"]) == (2048, 0.5)


def test_rule_variants_include_no_next_size_counting_as_the_knee():
    rows = table((65536, 0.5, 2.6, 1.6, 3.0, 0.0, 1.5, 1.0), (98304, 0.5, 2.2, 1.1, 1.3, 0.0, 1.5, 1.0))
    found = {row["change"]: (row["vocab"], row["alpha"]) for row in rule_variants(rows)}
    assert found["none (as frozen)"] == ("", "")
    assert found["no next size counts as meeting the knee clause"] == (98304, 0.5)
    assert found["parity limit 1.35"] == (98304, 0.5)


def test_digit_bound_counts_what_three_digit_groups_save():
    assert digit_bound(["a 12345 b 7", "99", "none"]) == (8, 4)


E4_ALPHA_03 = Path("data/E4/alpha0.3")
E4_TOKENIZER = Path("data/E4/tok/alpha0.3/tokenizer_262144.json")


_E4_NEEDS = [E4_TOKENIZER, E4_ALPHA_03 / MANIFEST, Path("data/E4/pool"), Path("data/E3"), Path("data/flores200")]


@pytest.mark.slow
@pytest.mark.skipif(not all(path.exists() for path in _E4_NEEDS),
                    reason=f"missing {', '.join(str(p) for p in _E4_NEEDS if not p.exists())} "
                           f"(experiments/E4/run.sh rebuilds data/E4)")
def test_measure_tokenizer_matches_committed_row():
    """The body of ``sweep`` for one tokenizer: the committed row, to the CSV's six decimals."""
    sweep_rows = pd.read_csv("experiments/E4/results/sweep.csv", dtype=str)
    committed = sweep_rows[(sweep_rows.alpha == "0.3") & (sweep_rows.vocab == "262144")].iloc[0]
    references = pd.read_csv("experiments/E4/results/references.csv").set_index("tokenizer")
    sets = e4.domain_sets(Path("data/E3"), Path("experiments/E3/results"), Path("experiments/E3/sources.yaml"))
    held = e4.held_out_parts(E4_ALPHA_03, Path("data/E4/pool"), Path("data/E3"))
    sentences = flores.load_flores(Path("data/flores200"), list(flores.LANGS))
    row, long = e4.measure_tokenizer(E4_TOKENIZER, "ours-0.3-262144", sentences, sets, held,
                                     references.loc["o200k"].to_dict())
    shared = [column for column in sweep_rows.columns if column not in ("alpha", "vocab", "chosen")]
    assert list(row) == shared
    for column in shared:
        value = row[column]
        if isinstance(value, float):
            assert value == pytest.approx(float(committed[column]), abs=5e-7), column
        else:
            assert str(value) == committed[column], column
    assert {r["domain"] for r in long} == {"flores", "code", "math", "science", "agentic"}

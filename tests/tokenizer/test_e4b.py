import hashlib
import json
import shutil
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest
from tokenizers import Tokenizer

from bda.tokenizer import e4b
from bda.tokenizer.budget import BUCKETS, combine, piece_bucket, split_corpus, split_pieces, train_buckets
from bda.tokenizer.corpus import read_corpus
from bda.tokenizer.e2 import write_csv
from bda.tokenizer.e4b import (
    allocation,
    budgets_for,
    check_baseline,
    count_pieces,
    decide_budgets,
    depths_for,
    load_proxy_tokenizer,
    thin,
)
from bda.tokenizer.train_bpe import train_raw
from bda.tokenizer.truncate import truncate

INDIC = ["hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as"]
OTHER_INDIC = ["Devanagari", "Bengali", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam"]


def toy_tokenizer(tmp_path, merges):
    data = json.loads(train_raw([], 256, 2).to_str())
    for left, right in merges:
        data["model"]["vocab"].setdefault(left + right, len(data["model"]["vocab"]))
        data["model"]["merges"].append([left, right])
    tokenizer = Tokenizer.from_str(json.dumps(data))
    tokenizer.add_special_tokens(["<|endoftext|>"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def test_allocation_gives_each_id_to_the_bucket_that_uses_it_most(tmp_path):
    # ids: "ab" and "cd" are used by Latin and Bengali, "zq" by nothing; the special and the bytes are not counted
    path = toy_tokenizer(tmp_path, [("a", "b"), ("c", "d"), ("z", "q")])
    got = allocation(path, {"Latin": Counter({"ab": 3, "cd": 1}), "Bengali": Counter({"cd": 5})})
    assert got == {"Latin": 1, "Bengali": 1, "unseen": 1}


def test_allocation_takes_the_earlier_bucket_on_a_tie_and_counts_repeats(tmp_path):
    path = toy_tokenizer(tmp_path, [("a", "b"), ("c", "d")])
    # "ab": 2 in each, so Latin (earlier in BUCKETS). "cd": a list of pieces, Bengali's three occurrences win
    got = allocation(path, {"Bengali": ["ab", "ab", "cd", "cd", "cd"], "Latin": ["ab", "ab", "cd"]})
    assert got == {"Latin": 1, "Bengali": 1, "unseen": 0}


def toy_base():
    return {"Latin": 100, "Arabic": 10, "Gurmukhi": 10, "Bengali": 30, "unseen": 2}


def test_budgets_for_sums_to_total_and_boosts():
    setting = {"boost": ["Arabic", "Gurmukhi"], "factor": 2.0, "take_from": "all_other"}
    got = budgets_for(setting, toy_base(), 152)
    assert got["Arabic"] == 20 and got["Gurmukhi"] == 20
    assert sum(got.values()) == 152 and "unseen" not in got
    # the extra comes out of the others in proportion to their base
    assert got["Latin"] / got["Bengali"] == pytest.approx(100 / 30, rel=0.05)


def test_budgets_for_control_only_spreads_the_unseen():
    got = budgets_for({"boost": [], "factor": 1.0, "take_from": []}, toy_base(), 152)
    assert got == {"Latin": 102, "Arabic": 10, "Gurmukhi": 10, "Bengali": 30}  # the remainder goes to the largest
    assert sum(got.values()) == 152


def test_budgets_for_takes_only_from_the_named_buckets():
    base = {"Latin": 1000, "Arabic": 100, "Gurmukhi": 100, "Bengali": 300, "Tamil": 100, "common": 50, "unseen": 0}
    setting = {"boost": ["Arabic", "Gurmukhi"], "factor": 2.0, "take_from": OTHER_INDIC}
    got = budgets_for(setting, base, 1650)
    assert (got["Latin"], got["common"]) == (1000, 50)  # code and math keep theirs
    assert (got["Arabic"], got["Gurmukhi"]) == (200, 200)
    assert (got["Bengali"], got["Tamil"]) == (150, 50) and sum(got.values()) == 1650


def test_budgets_for_refuses_to_take_more_than_there_is():
    setting = {"boost": ["Arabic"], "factor": 50.0, "take_from": ["Bengali"]}
    with pytest.raises(ValueError, match="take_from"):
        budgets_for(setting, toy_base(), 152)


def test_depths_are_the_largest_budget_over_the_settings_with_a_margin():
    budgets = {"S0": {"Latin": 100, "Arabic": 10}, "S1": {"Latin": 90, "Arabic": 20}}
    assert depths_for(budgets, 1.1) == {"Latin": 110, "Arabic": 22}  # 1.1 * 100 is not rounded up to 111
    assert depths_for({"S0": {"Latin": 100, "other": 0}}, 1.1)["other"] == 0


def e4_row(**changed):
    row = {"setting": "E4", "fertility_en": 1.243, "code_tpu": 1.600, "math_tpu": 1.118}
    row |= {f"parity_{lang}": 1.2 for lang in INDIC} | {"parity_ur": 1.300, "parity_pa": 1.331}
    return row | changed


def setting_row(name, *, ur=-0.030, pa=-0.031, others=0.010, en=0.0, code=1.009, math=1.0, **changed):
    base = e4_row()
    row = {"setting": name, "fertility_en": base["fertility_en"] + en, "code_tpu": base["code_tpu"] * code,
           "math_tpu": base["math_tpu"] * math}
    row |= {f"parity_{lang}": base[f"parity_{lang}"] + others for lang in INDIC}
    row |= {"parity_ur": base["parity_ur"] + ur, "parity_pa": base["parity_pa"] + pa}
    return row | changed


@pytest.mark.parametrize(("change", "passes"), [
    ({}, True),
    ({"pa": -0.029}, False),
    ({"ur": -0.029}, False),
    ({"parity_bn": 1.2 + 0.011}, False),
    ({"en": 0.011}, False),
    ({"en": 0.010}, True),
    ({"math": 0.99}, False),  # "less than 1%", so exactly 1% fails
    ({"code": 1.010}, False),
    ({"math": 1.0099}, True),
])
def test_decide_budgets_clauses(change, passes):
    decision = decide_budgets(e4_row(), [setting_row("S1", **change)])
    assert decision["adopted"] == ("S1" if passes else None)
    assert decision["passing"] == (["S1"] if passes else [])
    assert any(reason.startswith("S1") for reason in decision["reasons"])


def test_decide_budgets_adopts_the_lowest_urdu_and_punjabi_parity():
    rows = [setting_row("S1", ur=-0.031), setting_row("S2", ur=-0.040), setting_row("S3", ur=-0.040)]
    decision = decide_budgets(e4_row(), rows)
    assert decision["passing"] == ["S1", "S2", "S3"]
    assert decision["adopted"] == "S2"  # S3 ties, and the earlier setting wins


def test_decide_budgets_never_adopts_control():
    decision = decide_budgets(e4_row(), [setting_row("S0"), setting_row("S1", pa=-0.020)])
    assert decision["adopted"] is None and decision["passing"] == ["S0"]
    assert any("control" in reason for reason in decision["reasons"])
    assert decide_budgets(e4_row(), [setting_row("S0", ur=-0.5), setting_row("S1")])["adopted"] == "S1"


def test_load_proxy_tokenizer_checks_sha(tmp_path):
    (tmp_path / "tok.json").write_text("{}", encoding="utf-8")
    record = tmp_path / "proxy_tokenizer.json"
    good = hashlib.sha256(b"{}").hexdigest()
    record.write_text(json.dumps({"path": "tok.json", "sha256": good, "rebuild": "make tok"}), encoding="utf-8")
    assert load_proxy_tokenizer(record, tmp_path) == (tmp_path / "tok.json", good)
    record.write_text(json.dumps({"path": "tok.json", "sha256": "0" * 64, "rebuild": "make tok"}), encoding="utf-8")
    with pytest.raises(ValueError, match="make tok"):
        load_proxy_tokenizer(record, tmp_path)
    (tmp_path / "tok.json").unlink()
    with pytest.raises(FileNotFoundError, match="make tok"):
        load_proxy_tokenizer(record, tmp_path)


def test_thin_keeps_a_share_spread_over_the_whole_stream():
    assert list(thin(range(10), 0.4)) == [2, 4, 7, 9]
    assert list(thin(range(5), 1.0)) == [0, 1, 2, 3, 4]


def test_count_pieces_counts_every_piece_in_its_bucket(corpus_dir):
    documents = list(read_corpus(corpus_dir))[:300]
    got = count_pieces(documents, workers=2)
    assert tuple(got) == BUCKETS
    expected = Counter(piece for document in documents for piece in split_pieces(document))
    assert sum(got.values(), Counter()) == expected
    assert all(piece_bucket(piece) == bucket for bucket, counts in got.items() for piece in counts)
    assert count_pieces(documents, workers=1) == got


def test_a_smaller_combine_is_byte_identical_to_the_cut(corpus_dir, tmp_path):
    split_corpus(corpus_dir, tmp_path / "buckets", workers=1)
    depths = dict.fromkeys(BUCKETS, 600)
    buckets = train_buckets(tmp_path / "buckets", depths, tmp_path / "tok")
    budgets = dict.fromkeys(BUCKETS, 250)
    big = combine(buckets, budgets, 3000, tmp_path / "big" / "tokenizer.json", depths=depths)
    small = combine(buckets, budgets, 1500, tmp_path / "small" / "tokenizer.json", depths=depths)
    assert truncate(big, 1500, tmp_path / "cut.json").read_bytes() == small.read_bytes()


def test_check_baseline_holds_the_row_to_the_csvs_six_decimals():
    committed = {"merges": "261632", "parity_ur": "1.300208", "tag": "measured"}
    check_baseline({"merges": 261632, "parity_ur": 1.3002084, "tag": "measured"}, committed)
    with pytest.raises(ValueError, match="parity_ur"):
        check_baseline({"merges": 261632, "parity_ur": 1.300210, "tag": "measured"}, committed)


# decide, the proxy and the interference table, on a tiny experiment folder

WANTED = ["mean_indic_fertility", "mean_indic_parity", "fertility_en", *[f"fertility_{lang}" for lang in INDIC],
          *[f"parity_{lang}" for lang in INDIC], "code_tpu", "math_tpu"]
SMALL, FULL = 1500, 3000


@pytest.fixture(scope="module")
def tiny_buckets(corpus_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("e4b_tiny")
    split_corpus(corpus_dir, out / "buckets", workers=1)
    train_buckets(out / "buckets", dict.fromkeys(BUCKETS, 600), out / "tok")
    return out / "tok", count_pieces(list(read_corpus(corpus_dir))[:100], workers=1)


def fake_measure(path, name, sentences, sets, held, o200k):
    """A row that depends only on the tokenizer, so that decide can run without FLORES and E3."""
    row = dict.fromkeys(WANTED, 1.25)
    return row | {"tokenizer_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, []


@pytest.fixture
def experiment(tiny_buckets, tmp_path, monkeypatch):
    """A folder as the steps before ``decide`` leave it: two settings of ``FULL`` tokens, their interference, and
    E4's 64K cut with its record.
    """
    monkeypatch.setattr(e4b, "PROXY_VOCAB", SMALL)
    monkeypatch.setattr(e4b, "_measurement", lambda args: ({}, [], (), {}))
    monkeypatch.setattr(e4b, "measure_tokenizer", fake_measure)
    buckets, held = tiny_buckets
    args = SimpleNamespace(exp=tmp_path / "exp", data=tmp_path / "data", e4_exp=tmp_path / "e4",
                           figures=tmp_path / "figures")
    results = args.exp / "results"
    results.mkdir(parents=True)
    shutil.copytree(buckets, args.data / "tok" / "buckets")
    for bucket, counts in held.items():
        e4b._write_counts(args.data / "held_pieces" / f"{bucket}.parquet", counts)
    e4_cut = tmp_path / "e4_64k.json"
    (args.exp / "settings.yaml").write_text(json.dumps({
        "total_tokens": FULL, "e4_alpha": 0.3, "e4_proxy": str(e4_cut),
        "settings": {"S0": {}, "S1": {}}}), encoding="utf-8")
    budgets = dict.fromkeys(BUCKETS, 250) | {"common": 400, "other": 0}
    rows = [{"bucket": bucket, "e4_ids": 1, "budget_S0": budgets[bucket],
             "budget_S1": budgets[bucket] * (2 if bucket == "Arabic" else 1), "depth": 600} for bucket in BUCKETS]
    write_csv(results / "allocation.csv", [*rows, {"bucket": "unseen", "e4_ids": 0, "budget_S0": "",
                                                   "budget_S1": "", "depth": ""}])
    e4b.combine_settings(args)
    truncate(args.data / "tok" / "S0" / f"tokenizer_{FULL}.json", SMALL, e4_cut)
    sha = hashlib.sha256(e4_cut.read_bytes()).hexdigest()
    (args.e4_exp / "results").mkdir(parents=True)
    (args.e4_exp / "results" / "decision.json").write_text(
        json.dumps({"proxy": {"sha256": sha, "rebuild": "make e4"}}), encoding="utf-8")
    write_csv(args.e4_exp / "results" / "sweep.csv",
              [{"alpha": 0.3, "vocab": SMALL, **fake_measure(e4_cut, "E4", {}, [], (), {})[0]}])
    write_csv(results / "interference.csv", e4b._interference_rows(
        args, {name: args.data / "tok" / name / f"tokenizer_{FULL}.json" for name in ("S0", "S1")}))
    return args


def settings_rows(args, **s1):
    rows = [e4_row(), setting_row("S0", ur=-0.001, pa=-0.001, others=0.0, code=1.0),
            setting_row("S1", **s1)]
    write_csv(args.exp / "results" / "settings_rows.csv", rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_decide_adopts_and_records_the_proxy(experiment):
    args, results = experiment, experiment.exp / "results"
    settings_rows(args)
    e4b.decide(args)
    e4b.decide(args)  # a second run leaves the same tables, not the proxy's interference twice
    assert read_json(results / "decision.json")["adopted"] == "S1"
    record = read_json(results / "proxy_tokenizer.json")
    path = args.data / "tok" / "S1_64k" / f"tokenizer_{SMALL}.json"
    assert (record["setting"], record["path"], record["vocab"]) == ("S1", path.as_posix(), SMALL)
    assert record["eos_id"] == Tokenizer.from_file(str(path)).token_to_id("<|endoftext|>") is not None
    assert load_proxy_tokenizer(results / "proxy_tokenizer.json") == (path, record["sha256"])
    at_64k = pd.read_csv(results / "settings_rows_64k.csv")
    assert at_64k["setting"].tolist() == ["E4", "S0", "S1"] and set(at_64k["vocab"]) == {SMALL}
    shas = dict(zip(at_64k["setting"], at_64k["tokenizer_sha256"], strict=True))
    assert shas["S1"] == record["sha256"]
    control = args.data / "tok" / "S0_64k" / f"tokenizer_{SMALL}.json"
    assert shas["S0"] == hashlib.sha256(control.read_bytes()).hexdigest()
    table = pd.read_csv(results / "interference.csv")
    assert table["setting"].unique().tolist() == ["S0", "S1", "S1_64k"]
    assert not table.duplicated(["setting", "bucket"]).any()


def test_decide_falls_back_to_e4s_cut_when_nothing_passes(experiment):
    args, results = experiment, experiment.exp / "results"
    settings_rows(args, pa=-0.020)
    e4b.decide(args)
    assert read_json(results / "decision.json")["adopted"] is None
    record = read_json(results / "proxy_tokenizer.json")
    cut = read_json(args.exp / "settings.yaml")["e4_proxy"]
    assert (record["setting"], record["path"], record["rebuild"]) == (None, cut, "make e4")
    assert record["sha256"] == read_json(args.e4_exp / "results" / "decision.json")["proxy"]["sha256"]
    assert "no setting passes" in record["source"]
    assert pd.read_csv(results / "settings_rows_64k.csv")["setting"].tolist() == ["E4", "S0"]
    assert pd.read_csv(results / "interference.csv")["setting"].unique().tolist() == ["S0", "S1"]


@pytest.mark.parametrize("adopted", [None, "S1"])
def test_proxy_refuses_a_cut_that_is_not_e4s(experiment, adopted):
    # E4's 64K cut is the fallback proxy and the baseline of the 64K table, so it is checked either way
    args = experiment
    settings_rows(args, **({"pa": -0.020} if adopted is None else {}))
    cut = read_json(args.exp / "settings.yaml")["e4_proxy"]
    with open(cut, "a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="make e4"):
        e4b.decide(args)


def test_proxy_of_an_adopted_setting_is_its_cut(experiment):
    args = experiment
    path, source = e4b._proxy(args, "S1")
    full = args.data / "tok" / "S1" / f"tokenizer_{FULL}.json"
    assert path.read_bytes() == truncate(full, SMALL, args.data / "cut.json").read_bytes()
    assert "S1" in source and not path.with_name("cut.json").exists()
    assert json.loads((path.parent / "budget_report.json").read_text(encoding="utf-8"))["written"]


def test_interference_rows_cover_the_buckets_with_pieces_and_a_budget(experiment):
    args = experiment
    combined = {name: args.data / "tok" / name / f"tokenizer_{FULL}.json" for name in ("S1", "S0")}
    rows = e4b._interference_rows(args, combined)
    held = {bucket: e4b._read_counts(args.data / "held_pieces" / f"{bucket}.parquet") for bucket in BUCKETS}
    used = [bucket for bucket in BUCKETS if held[bucket] and bucket != "other"]
    assert [(row["setting"], row["bucket"]) for row in rows] == [(name, bucket) for name in combined
                                                                 for bucket in used]
    for row in rows:
        assert row["held_pieces"] == sum(held[row["bucket"]].values())
        assert row["different_pieces"] == len(held[row["bucket"]])
        assert row["taken"] <= row["budget"] and 0 <= row["interference"] < 0.05
    assert {row["budget"] for row in rows if row["bucket"] == "Arabic"} == {250, 500}

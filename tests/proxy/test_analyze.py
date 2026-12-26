"""The δ rule, the paired bootstrap, what may be paired, and the fix-delta and compare CLI."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bda.proxy import analyze

SLICES = ("agentic_json", "en_global", "indic.bn", "indic.hi")
N = 200


def base_docs(seed=0):
    """The documents of every run: their bytes, and each document's own difficulty in bpb."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"slice": np.repeat(SLICES, N),
                         "doc_id": [f"{s}-{i}" for s in SLICES for i in range(N)],
                         "bytes": rng.integers(200, 2000, len(SLICES) * N),
                         "tokens": rng.integers(50, 500, len(SLICES) * N),
                         "own_bpb": rng.normal(1.5, 0.3, len(SLICES) * N)})


def make_run(arm, seed, shift=0.0, noise=0.0, *, manifest=None, record=None):
    """A run whose every document scores its own bpb + ``shift`` (+ per-document noise)."""
    d = base_docs()
    bpb = d.pop("own_bpb") + shift + noise * np.random.default_rng([seed, len(arm)]).normal(size=len(d))
    d.insert(2, "bits", bpb * d["bytes"])
    full = {"arm": arm, "mix_name": arm, "seed": seed, "platform": "kaggle-t4", "device_name": "Tesla T4",
            "precision": "fp16", "ns_dtype": "fp32", "branch": None, "branch_parent_step": None,
            "tokenizer_sha256": "t" * 64, "model": {"n_layer": 8}, "params": {"total": 1}, "total_tokens": 100,
            "step_tokens": 10, "steps": 10, "schedule": {"warmup_steps": 1, "decay_start": 8}, "torch": "2.16.0",
            "weights_sha256": f"mix-{arm}", "train_shard_set_sha256": f"shards-{arm}",
            "optim_config": {"muon_lr": 0.006}, "grad_clip": 1.0, "resume_mismatches": [],
            "code_files_sha256": {"train.py": "h" * 64}, "args": {"resume": False},
            "git": {"commit": "c" * 40, "dirty": False}} | (manifest or {})
    ev = {"device": "cuda", "device_name": "Tesla T4", "precision": "fp16", "window": 1024, "stride": 512,
          "eval_shard_set_sha256": "e" * 64, "tokenizer_sha256": full["tokenizer_sha256"],
          "git": {"commit": "c" * 40, "dirty": False}} | (record or {})
    return analyze.Run(arm, seed, d, full, ev, None)


def b0(seeds=(1, 2, 3), noise=0.0):
    return [make_run("B0", s, noise=noise) for s in seeds]


DELTA = dict.fromkeys([*SLICES, "indic_mean", "pooled"], 0.005)


# ------------------------------------------------------------------------------------------------------------- delta
def _level(values):
    """One-slice runs whose bpb is ``values``, one per seed."""
    runs = []
    for seed, value in enumerate(values):
        docs = pd.DataFrame({"slice": ["en_global"] * 2, "doc_id": ["a", "b"], "bits": [value * 100.0, value * 300.0],
                             "bytes": [100, 300], "tokens": [10, 30]})
        template = make_run("B0", seed)
        runs.append(analyze.Run("B0", seed, docs, template.manifest, template.eval_record, None))
    return runs


def test_fix_delta_floor_and_sd():
    assert analyze.fix_delta(_level([1.000, 1.001, 1.002]))["en_global"] == pytest.approx(0.005)
    found = analyze.fix_delta(_level([1.00, 1.01, 1.02]))
    assert found["en_global"] == pytest.approx(0.02)
    assert found["pooled"] == pytest.approx(0.02)


def test_fix_delta_has_every_group():
    assert set(analyze.fix_delta(b0())) == {*SLICES, "indic_mean", "pooled"}


@pytest.mark.parametrize("seeds", [(1,), (1, 2), (1, 2, 3, 4), (1, 2, 2)])
def test_fix_delta_needs_exactly_three_seeds(seeds):
    with pytest.raises(ValueError, match="3 seeds"):
        analyze.fix_delta(b0(seeds=seeds))


def test_fix_delta_takes_one_arm():
    with pytest.raises(ValueError, match="one arm"):
        analyze.fix_delta([make_run("B0", 1), make_run("X", 2)])


# ----------------------------------------------------------------------------------------------------------- compare
def test_bootstrap_flags_planted_difference():
    runs = b0(noise=0.01) + [make_run("X", s, shift=-0.02, noise=0.01) for s in (1, 2, 3)]
    table = analyze.compare(runs, delta=DELTA, n_boot=500)
    assert list(table.columns[:7]) == ["arm", "slice", "delta_mean", "ci_low", "ci_high", "seeds", "verdict"]
    assert set(table["slice"]) == {*SLICES, "indic_mean", "pooled"}
    assert set(table["arm"]) == {"X"}
    assert (table["verdict"] == "better").all()
    assert table["delta_mean"].to_numpy() == pytest.approx(-0.02, abs=0.002)
    assert (table["ci_low"] <= table["delta_mean"]).all()
    assert (table["delta_mean"] <= table["ci_high"]).all()
    assert (table["seeds"] == 3).all()
    assert (table["delta_threshold"] == 0.005).all()


def test_worse_is_the_other_side():
    table = analyze.compare(b0() + [make_run("X", s, shift=0.02) for s in (1, 2, 3)], delta=DELTA, n_boot=200)
    assert (table["verdict"] == "worse").all()


def test_small_consistent_difference_is_no_difference():
    table = analyze.compare(b0() + [make_run("X", s, shift=-0.001) for s in (1, 2, 3)], delta=DELTA, n_boot=200)
    assert (table["ci_high"] < 0).all()  # the interval excludes 0 ...
    assert (table["verdict"] == "no difference").all()  # ... but the difference is inside the noise band


def test_large_difference_with_an_interval_over_zero_is_no_difference():
    assert analyze.verdict(-0.02, -0.05, 0.01, 0.005) == "no difference"
    assert analyze.verdict(-0.02, -0.03, -0.01, 0.005) == "better"
    assert analyze.verdict(0.02, 0.01, 0.03, 0.005) == "worse"
    assert analyze.verdict(0.02, 0.01, 0.03, 0.03) == "no difference"


def test_agentic_json_rows_are_flagged():
    table = analyze.compare(b0() + [make_run("X", 1, shift=-0.02)], delta=DELTA, n_boot=100)
    notes = table.set_index("slice")["note"]
    assert notes[notes != ""].to_dict() == {
        "agentic_json": "documents not independent: CI optimistic",
        "pooled": "includes agentic_json: documents not independent: CI optimistic"}
    assert (table["seeds"] == 1).all()  # only the shared seed


def test_compare_is_reproducible():
    runs = b0(noise=0.01) + [make_run("X", s, noise=0.01) for s in (1, 2, 3)]
    pd.testing.assert_frame_equal(analyze.compare(runs, delta=DELTA, n_boot=200),
                                  analyze.compare(runs, delta=DELTA, n_boot=200))


def test_compare_refuses_missing_baseline_arms_seeds_or_delta():
    with pytest.raises(ValueError, match="no runs of the baseline"):
        analyze.compare([make_run("X", 1)], delta=DELTA)
    with pytest.raises(ValueError, match="no arm"):
        analyze.compare(b0(), delta=DELTA)
    with pytest.raises(ValueError, match="no seed"):
        analyze.compare([*b0(), make_run("X", 9)], delta=DELTA)
    with pytest.raises(ValueError, match="no δ for"):
        analyze.compare([*b0(), make_run("X", 1)], delta={"pooled": 0.005})


def test_check_same_docs_refuses_mismatch():
    analyze.check_same_docs(b0())
    for change in ({"doc_id": "other"}, {"bytes": 1}, {"slice": "other"}):
        other = make_run("X", 1)
        for column, value in change.items():
            other.docs.loc[3, column] = value
        with pytest.raises(ValueError, match="documents"):
            analyze.check_same_docs([*b0(), other])
    short = make_run("X", 1)
    short.docs = short.docs.iloc[1:]
    with pytest.raises(ValueError, match="documents"):
        analyze.compare([*b0(), short], delta=DELTA)


@pytest.mark.parametrize(("manifest", "record", "key"), [
    ({"device_name": "Tesla P100"}, None, "device_name"),
    ({"platform": "mac-mps"}, None, "platform"),
    ({"precision": "bf16"}, None, "precision"),
    ({"tokenizer_sha256": "u" * 64}, None, "tokenizer_sha256"),
    ({"total_tokens": 200}, None, "total_tokens"),
    (None, {"precision": "fp32"}, "precision"),
    (None, {"device_name": "cpu"}, "device_name"),
    (None, {"window": 512}, "window"),
    (None, {"stride": 1024}, "stride"),
    (None, {"eval_shard_set_sha256": "f" * 64}, "eval_shard_set_sha256"),
])
def test_runs_of_another_setup_are_not_paired(manifest, record, key):
    runs = [*b0(), make_run("X", 1, manifest=manifest, record=record)]
    with pytest.raises(ValueError, match=key):
        analyze.compare(runs, delta=DELTA)
    mixed = [*b0(seeds=(1, 2)), make_run("B0", 3, manifest=manifest, record=record)]
    with pytest.raises(ValueError, match=key):
        analyze.fix_delta(mixed)


@pytest.mark.parametrize(("key", "value"), [
    ("weights_sha256", "another mix"),
    ("train_shard_set_sha256", "other shards"),
    ("schedule", {"warmup_steps": 1, "decay_start": 9}),
    ("optim_config", {"muon_lr": 0.003}),
    ("grad_clip", 0.5),
])
def test_the_seeds_of_one_arm_are_the_same_run(key, value):
    with pytest.raises(ValueError, match=key):
        analyze.fix_delta([*b0(seeds=(1, 2)), make_run("B0", 3, manifest={key: value})])
    arm = [make_run("X", 1), make_run("X", 2, manifest={key: value})]
    with pytest.raises(ValueError, match=key):
        analyze.compare([*b0(), *arm], delta=DELTA, n_boot=10)
    # between arms it may differ: that may be what is studied
    other = [make_run("X", s, manifest={key: value}) for s in (1, 2)]
    analyze.compare([*b0(), *other], delta=DELTA, n_boot=10)


def test_the_setup_line_names_changed_and_uncommitted_code():
    assert "resumed" not in analyze.setup_line(b0())
    assert "uncommitted" not in analyze.setup_line(b0())
    changed = make_run("B0", 2, manifest={"resume_mismatches": [{"step": 5, "key": "torch"}]})
    trained = make_run("B0", 3, manifest={"git": {"commit": "c" * 40, "dirty": True}})
    scored = make_run("B0", 1, record={"git": {"commit": "c" * 40, "dirty": True}})
    with pytest.warns(RuntimeWarning) as caught:
        line = analyze.setup_line([scored, changed, trained])
    assert "resumed with another torch: B0/2" in line
    assert "uncommitted changes when trained: B0/3" in line
    assert "uncommitted changes when scored: B0/1" in line
    assert len(caught) == 3


# --------------------------------------------------------------------------------------------------- runs on disk, CLI
def save_run(root, run):
    base = root / run.arm / (f"s{run.seed}" + (f"-{run.replica}" if run.replica else ""))
    (base / "eval").mkdir(parents=True)
    (base / "run_manifest.json").write_text(json.dumps(run.manifest | {"model_sha256": "m"}))
    counts = {"model_sha256": "m", "docs": len(run.docs), "tokens": int(run.docs["tokens"].sum())}
    (base / "eval" / "eval.json").write_text(json.dumps(run.eval_record | counts))
    run.docs.to_csv(base / "eval" / "docs.csv.gz", index=False)
    return base


def test_load_runs_refuses_a_run_that_was_not_scored(tmp_path):
    for run in b0():
        base = save_run(tmp_path, run)
    (base / "eval" / "docs.csv.gz").unlink()
    with pytest.raises(ValueError, match="not scored"):
        analyze.load_runs(tmp_path)


def test_load_runs_refuses_one_seed_twice_and_an_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="no runs"):
        analyze.load_runs(tmp_path)
    save_run(tmp_path, make_run("B0", 1))
    save_run(tmp_path / "again", make_run("B0", 1))
    with pytest.raises(ValueError, match="two runs"):
        analyze.load_runs(tmp_path)


def test_cli_fix_delta_then_compare(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "delta.json"
    for run in b0(noise=0.01):
        save_run(runs, run)
    # an arm that is there but not scored is not read while δ is fixed
    arm = save_run(runs, make_run("X", 1, shift=-0.02))
    (arm / "eval" / "docs.csv.gz").rename(arm / "docs.later")
    analyze.main(["--runs-dir", str(runs), "--baseline", "B0", "--fix-delta", "--out", str(out)])
    written = json.loads(out.read_text())
    assert written["tag"] == "measured"
    assert written["seeds"] == [1, 2, 3]
    assert set(written["delta"]) == {*SLICES, "indic_mean", "pooled"}
    for part in ("seeds 1, 2, 3", "Tesla T4", "fp16", "100 tokens", "n_layer", "decay from step 8",
                 "windows of 1024, stride 512", "eval shard set sha256 " + "e" * 64):
        assert part in written["setup"]
    assert "percentile" not in written["setup"]  # δ has no bootstrap in it
    assert written["baseline_settings"] == {
        "weights_sha256": "mix-B0", "train_shard_set_sha256": "shards-B0",
        "schedule": {"warmup_steps": 1, "decay_start": 8}, "optim_config": {"muon_lr": 0.006}, "grad_clip": 1.0}
    with pytest.raises(SystemExit, match="written once"):
        analyze.main(["--runs-dir", str(runs), "--fix-delta", "--out", str(out)])

    (arm / "docs.later").rename(arm / "eval" / "docs.csv.gz")
    table_path = tmp_path / "compare.csv"
    analyze.main(["--runs-dir", str(runs), "--delta", str(out), "--out", str(table_path), "--n-boot", "1000"])
    table = pd.read_csv(table_path, keep_default_na=False)
    assert set(table["arm"]) == {"X"}
    assert set(table["verdict"]) == {"better"}
    sidecar = json.loads(table_path.with_suffix(".json").read_text())
    assert sidecar["tag"] == "measured"
    assert "Tesla T4" in sidecar["setup"]
    assert "2.5–97.5 percentile, B=1000, seed=0" in sidecar["setup"]
    assert "eval shard set sha256 " + "e" * 64 in sidecar["setup"]
    assert "measured" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        analyze.main(["--runs-dir", str(runs), "--delta", str(out), "--out", str(table_path), "--n-boot", "999"])
    assert "at least 1,000" in capsys.readouterr().err


@pytest.mark.parametrize("seeds", [(1, 2), (1, 2, 3, 4)])
def test_cli_fix_delta_needs_three_seeds(tmp_path, seeds):
    for run in b0(seeds=seeds):
        save_run(tmp_path / "runs", run)
    with pytest.raises(SystemExit, match="3 seeds"):
        analyze.main(["--runs-dir", str(tmp_path / "runs"), "--fix-delta", "--out", str(tmp_path / "delta.json")])


def test_cli_refuses_a_delta_of_another_setup(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "delta.json"
    for run in b0():
        save_run(runs, run)
    analyze.main(["--runs-dir", str(runs), "--fix-delta", "--out", str(out)])
    other = tmp_path / "other"
    for run in [*b0(), make_run("X", 1)]:
        run.manifest["platform"] = "mac-mps"
        save_run(other, run)
    with pytest.raises(ValueError, match="platform"):
        analyze.main(["--runs-dir", str(other), "--delta", str(out), "--out", str(tmp_path / "c.csv")])


# ------------------------------------------------------------------------------------------------- same-seed repeats
def replica(seed=3, **changes):
    """A repeat of B0's seed ``seed``: its manifest names the replica ``rep``."""
    run = make_run("B0", seed, **{"shift": 0.5} | changes)
    run.manifest["replica"] = run.replica = "rep"
    return run


def test_fix_delta_leaves_replicas_out():
    with pytest.warns(RuntimeWarning, match="replica.*B0/3 \\[rep\\]"):
        assert analyze.fix_delta([*b0(noise=0.01), replica()]) == analyze.fix_delta(b0(noise=0.01))


def test_fix_delta_still_needs_three_seeds_beside_a_replica():
    with pytest.raises(ValueError, match="3 seeds"):
        analyze.fix_delta([*b0(seeds=(1, 2)), replica(seed=2)])


def test_compare_leaves_replicas_out():
    runs = b0(noise=0.01) + [make_run("X", s, noise=0.01) for s in (1, 2, 3)]
    with pytest.warns(RuntimeWarning, match="replica"):
        table = analyze.compare([*runs, replica()], delta=DELTA, n_boot=100)
    pd.testing.assert_frame_equal(table, analyze.compare(runs, delta=DELTA, n_boot=100))


def test_load_runs_leaves_replicas_out_unless_asked(tmp_path):
    for run in [*b0(), replica()]:
        base = save_run(tmp_path, run)
    with pytest.warns(RuntimeWarning, match="replica"):
        assert [(r.seed, r.replica) for r in analyze.load_runs(tmp_path)] == [(1, None), (2, None), (3, None)]
    assert [(r.seed, r.replica) for r in analyze.load_runs(tmp_path, replicas=True)] == [
        (1, None), (2, None), (3, None), (3, "rep")]
    save_run(tmp_path / "again", replica())
    with pytest.raises(ValueError, match="two runs.*rep"):
        analyze.load_runs(tmp_path, replicas=True)
    (base / "eval" / "docs.csv.gz").unlink()  # a repeat that never got scored does not hold δ up
    shutil.rmtree(tmp_path / "again")
    with pytest.warns(RuntimeWarning, match="replica"):
        assert len(analyze.load_runs(tmp_path)) == 3


def hand_run(bits, *, tag=None, seed=1236, manifest=None, record=None):
    """en_global: two documents of 100 and 300 bytes; indic.hi: one of 100 bytes; ``bits`` of the three."""
    docs = pd.DataFrame({"slice": ["en_global", "en_global", "indic.hi"], "doc_id": ["a", "b", "c"], "bits": bits,
                         "bytes": [100, 300, 100], "tokens": [10, 30, 10]})
    template = make_run("B0", seed, manifest=manifest, record=record)
    template.manifest["replica"] = tag
    return analyze.Run("B0", seed, docs, template.manifest, template.eval_record, None, tag)


RUN_BITS, REP_BITS = [100.0, 300.0, 200.0], [102.0, 306.0, 195.0]
EXPECTED = {"en_global": (1.0, 1.02, 0.02), "indic.hi": (2.0, 1.95, -0.05), "indic_mean": (2.0, 1.95, -0.05),
            "pooled": (1.2, 1.206, 0.006)}


def check_expected(bpb):
    assert set(bpb) == set(EXPECTED)
    for name, (run, rep, difference) in EXPECTED.items():
        assert bpb[name] == pytest.approx({"run": run, "replica": rep, "difference": difference}, abs=1e-12), name


def test_repeat_diff_is_replica_minus_run_per_slice_and_pooled():
    others = [hand_run(RUN_BITS, seed=1234)]
    record = analyze.repeat_diff([*others, hand_run(REP_BITS, tag="rep"), hand_run(RUN_BITS)], arm="B0", seed=1236)
    assert (record["tag"], record["arm"], record["seed"], record["replica"]) == ("measured", "B0", 1236, "rep")
    check_expected(record["bpb"])
    assert record["setup"].startswith("measured: ") and "Tesla T4" in record["setup"]
    assert record["max_abs_difference"] == pytest.approx(0.05) and record["resumed"] == []


def test_repeat_diff_says_when_a_side_was_resumed():
    record = analyze.repeat_diff([hand_run(RUN_BITS), hand_run(REP_BITS, tag="rep", manifest={"args": {"resume": True}})],
                                 arm="B0", seed=1236)
    assert record["resumed"] == ["B0/1236 [rep]"]


@pytest.mark.parametrize("changes", [
    {"manifest": {"device_name": "Tesla P100"}}, {"manifest": {"precision": "bf16"}},
    {"manifest": {"platform": "mac-mps"}}, {"manifest": {"torch": "2.17.0"}},
    {"manifest": {"code_files_sha256": {"train.py": "i" * 64}}},
    {"manifest": {"git": {"commit": "d" * 40, "dirty": False}}},
    {"record": {"git": {"commit": "d" * 40, "dirty": False}}},
    {"record": {"eval_shard_set_sha256": "f" * 64}}, {"record": {"precision": "fp32"}},
    {"manifest": {"train_shard_set_sha256": "other"}}, {"manifest": {"weights_sha256": "other"}},
], ids=lambda c: next(iter(next(iter(c.values())))) + " of the " + next(iter(c)))
def test_repeat_diff_refuses_another_setup(changes):
    with pytest.raises(ValueError, match="B0/1236 \\[rep\\]"):
        analyze.repeat_diff([hand_run(RUN_BITS), hand_run(REP_BITS, tag="rep", **changes)], arm="B0", seed=1236)


def test_repeat_diff_refuses_other_documents_or_a_missing_side():
    short = hand_run(REP_BITS, tag="rep")
    short.docs = short.docs.iloc[:2]
    with pytest.raises(ValueError, match="documents"):
        analyze.repeat_diff([hand_run(RUN_BITS), short], arm="B0", seed=1236)
    with pytest.raises(ValueError, match="replica"):
        analyze.repeat_diff([hand_run(RUN_BITS)], arm="B0", seed=1236)
    with pytest.raises(ValueError, match="no run"):
        analyze.repeat_diff([hand_run(REP_BITS, tag="rep")], arm="B0", seed=1236)
    two = [hand_run(RUN_BITS), hand_run(REP_BITS, tag="rep"), hand_run(REP_BITS, tag="rep2")]
    with pytest.raises(ValueError, match="rep2"):
        analyze.repeat_diff(two, arm="B0", seed=1236)


def test_cli_repeat_diff(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "results" / "repeat_diff.json"
    save_run(runs, hand_run(RUN_BITS))
    save_run(runs, hand_run(REP_BITS, tag="rep"))
    analyze.main(["--repeat-diff", "--runs-dir", str(runs), "--arm", "B0", "--seed", "1236", "--out", str(out)])
    written = json.loads(out.read_text())
    assert written["tag"] == "measured"
    check_expected(written["bpb"])
    printed = capsys.readouterr().out
    assert "measured: " in printed and "pooled" in printed and "+0.0060" in printed
    analyze.main(["--repeat-diff", "--runs-dir", str(runs), "--arm", "B0", "--seed", "1236"])  # --out is optional
    assert "-0.0500" in capsys.readouterr().out


@pytest.mark.parametrize(("argv", "says"), [
    (["--repeat-diff", "--arm", "B0"], "--seed"), (["--repeat-diff", "--seed", "1236"], "--arm"),
    (["--fix-delta"], "--out"),
])
def test_cli_asks_for_what_a_mode_needs(tmp_path, capsys, argv, says):
    with pytest.raises(SystemExit):
        analyze.main(["--runs-dir", str(tmp_path), *argv])
    assert says in capsys.readouterr().err


def test_repeat_diff_setup_line_tells_the_two_runs_apart():
    dirty = {"git": {"commit": "c" * 40, "dirty": True}}
    with pytest.warns(RuntimeWarning, match="uncommitted"):
        record = analyze.repeat_diff([hand_run(RUN_BITS, manifest=dirty),
                                      hand_run(REP_BITS, tag="rep", manifest=dirty)], arm="B0", seed=1236)
    assert "B0 seeds 1236, 1236 [rep]" in record["setup"]
    assert "uncommitted changes when trained: B0/1236, B0/1236 [rep]" in record["setup"]


# ------------------------------------------------------------------------------------------- the document scores file
def _move_docs(base, run, form):
    """Put the scored run's ``docs.csv.gz`` in ``form``: as it is, unpacked, or as Kaggle's upload left it."""
    packed = base / "eval" / "docs.csv.gz"
    if form == "gz":
        return
    packed.unlink()
    target = base / "eval" / "docs.csv"
    if form.startswith("folder"):
        target.mkdir()
        target /= "docs.csv.gz.tmp"
    run.docs.to_csv(target, index=False, compression="gzip" if form == "folder-gzip" else None)


@pytest.mark.parametrize("form", ["gz", "plain", "folder-plain", "folder-gzip"])
def test_load_runs_reads_every_form_of_the_docs_file(tmp_path, form):
    run = make_run("B0", 1)
    _move_docs(save_run(tmp_path, run), run, form)
    [found] = analyze.load_runs(tmp_path)
    pd.testing.assert_frame_equal(found.docs, run.docs, check_dtype=False)


@pytest.mark.parametrize("inside", [[], ["docs.csv.gz.tmp", "other"]], ids=["empty", "two files"])
def test_find_docs_refuses_a_folder_without_exactly_one_file(tmp_path, inside):
    (tmp_path / "docs.csv").mkdir()
    for name in inside:
        (tmp_path / "docs.csv" / name).write_text("x")
    with pytest.raises(ValueError, match=r"docs\.csv\.gz.*docs\.csv "):
        analyze.find_docs(tmp_path)


@pytest.mark.parametrize("record", [{"docs": 9_000, "tokens": 90_000}, {"docs": 8_999, "tokens": 89_991}],
                         ids=["a row short", "other tokens"])
def test_read_docs_refuses_short_file(tmp_path, record):
    path = tmp_path / "docs.csv"
    pd.DataFrame({"slice": "en_global", "doc_id": [str(i) for i in range(8_999)], "bits": 1.0, "bytes": 2,
                  "tokens": 10}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="8,999 documents and 89,990 tokens"):
        analyze.read_docs(path, record)
    assert len(analyze.read_docs(path, {"docs": 8_999, "tokens": 89_990})) == 8_999


# --------------------------------------------------------------------------------------------------- the setup line
def _schedule(decay_start, warmup=1):
    return {"warmup_steps": warmup, "decay_start": decay_start}


def branched(arm, seed, *, step=4272, decay_start=5600, parent_mix="mix-B0", manifest=None, **kwargs):
    """A branch at ``step`` of a run of ``parent_mix``."""
    full = {"steps": 6103, "schedule": _schedule(decay_start, warmup=0), "branch": f"{seed}" * 64,
            "branch_parent_step": step, "branch_parent_mix_sha256": parent_mix,
            "branch_parent_git": {"commit": "c" * 40, "dirty": False}, "mix_name": arm.split("@")[0]}
    return make_run(arm, seed, manifest=full | (manifest or {}), **kwargs)


def plain(arm, seed, **manifest):
    return make_run(arm, seed, manifest={"steps": 6103, "schedule": _schedule(5188, 305)} | manifest)


def test_setup_line_names_each_arms_schedule():
    runs = [plain("B0", 1234), plain("B0", 1235), branched("X@4272", 1234), branched("X@4272", 1235)]
    line = analyze.setup_line(runs)
    assert "; B0 seeds 1234, 1235: 6103 steps, WSD warmup 305, decay from step 5188; " in line
    assert ("; X@4272 seeds 1234, 1235: branched at step 4272 from a B0 checkpoint (parent sha256 "
            "1234123412, 1235123512), 1831 new steps to step 6103, no warmup, decay from step 5600; ") in line


@pytest.mark.parametrize(("parent_mix", "says"), [
    ("f" * 64, "from a checkpoint of the mix with sha256 ffffffffff"),
    (None, "from a checkpoint of an unrecorded mix"),
])
def test_setup_line_does_not_guess_the_parent_mix(parent_mix, says):
    assert says in analyze.setup_line([plain("B0", 1), branched("X@4272", 1, parent_mix=parent_mix)])


@pytest.mark.parametrize(("key", "shared", "other"), [("torch", "2.11.0+cu130", "2.12.1"), ("ns_dtype", "fp32", "bf16")])
def test_setup_line_lists_torch_set(key, shared, other):
    agree = [plain("B0", s, **{key: shared}) for s in (1, 2)]
    assert f"{key} {shared}" in analyze.setup_line(agree) and "(B0/" not in analyze.setup_line(agree)
    line = analyze.setup_line([*agree, plain("X", 1, **{key: other})])
    assert f"{key} {shared} (B0/1, B0/2), {other} (X/1)" in line


def test_setup_line_says_branched_from_for_what_the_parent_did():
    dirty = {"commit": "d" * 40, "dirty": True}
    entries = [{"step": 4272, "key": "code_files_sha256"}, {"step": 5000, "key": "torch"}]
    runs = [plain("B0", 1), branched("X@4272", 1, manifest={"resume_mismatches": entries, "branch_parent_git": dirty})]
    with pytest.warns(RuntimeWarning):
        line = analyze.setup_line(runs)
    assert "branched from a parent with another code_files_sha256: X@4272/1" in line
    assert "resumed with another torch: X@4272/1" in line  # after the branch: the branch's own
    assert "resumed with another code_files_sha256" not in line
    assert "branched from a parent trained with uncommitted changes (commit dddddddddd): X@4272/1" in line


def test_setup_line_says_when_the_parents_git_is_unrecorded():
    runs = [plain("B0", 1), branched("X@4272", 1, manifest={"branch_parent_git": None}), branched("X@4272", 2)]
    with pytest.warns(RuntimeWarning, match="parent git unrecorded"):
        line = analyze.setup_line(runs)
    assert line.endswith("; parent git unrecorded: X@4272/1")
    assert "unrecorded" not in analyze.setup_line([plain("B0", 1), branched("X@4272", 2)])


# ---------------------------------------------------------------------------------- the baseline against delta.json
def _fixed_delta(tmp_path):
    """A delta.json written from B0's seeds, as ``--fix-delta`` does."""
    for run in b0(noise=0.01):
        save_run(tmp_path / "fixed", run)
    path = tmp_path / "delta.json"
    analyze.main(["--runs-dir", str(tmp_path / "fixed"), "--fix-delta", "--out", str(path)])
    return path


def _compare_cli(tmp_path, delta, runs, baseline="B0"):
    """``--delta`` over ``runs`` saved in a fresh folder; the sidecar record."""
    folder = tmp_path / f"runs-{len(list(tmp_path.glob('runs-*')))}"
    for run in runs:
        save_run(folder, run)
    out = folder.with_suffix(".csv")
    analyze.main(["--runs-dir", str(folder), "--baseline", baseline, "--delta", str(delta), "--out", str(out),
                  "--n-boot", "1000"])
    return json.loads(out.with_suffix(".json").read_text())


def _off_by(run, bpb):
    run.docs["bits"] += bpb * run.docs["bytes"]
    return run


@pytest.mark.parametrize(("third", "says"), [
    (lambda: _off_by(make_run("B0", 3, noise=0.01), 1e-4), r"B0/3: bpb of agentic_json .*bpb_by_seed"),
    (lambda: make_run("B0", 3, noise=0.01, manifest={"train_shard_set_sha256": "other"}),
     r"B0/\d: train_shard_set_sha256"),
    (lambda: make_run("B0", 9, noise=0.01), r"B0/9: seed 9 "),
], ids=["another bpb", "other shards", "another seed"])
def test_compare_refuses_baseline_not_delta_runs(tmp_path, third, says):
    delta, arm = _fixed_delta(tmp_path), [make_run("X", 1, shift=-0.02)]
    assert _compare_cli(tmp_path, delta, b0(noise=0.01) + arm)["baseline"] == "B0"
    changed = third()
    runs = [make_run("B0", s, noise=0.01, manifest={k: changed.manifest[k] for k in analyze.SAME_IN_ARM})
            for s in (1, 2)]
    with pytest.raises(ValueError, match=says):
        _compare_cli(tmp_path, delta, [*runs, changed, *arm])


def test_compare_refuses_a_baseline_delta_was_not_fixed_on(tmp_path):
    with pytest.raises(ValueError, match="baseline 'X'"):
        _compare_cli(tmp_path, _fixed_delta(tmp_path), [*b0(noise=0.01), make_run("X", 1)], baseline="X")


def test_branch_baseline_checked_without_schedule(tmp_path):
    delta = _fixed_delta(tmp_path)
    fixed = json.loads(delta.read_text())
    same = {"weights_sha256": "mix-B0", "train_shard_set_sha256": "shards-B0"}  # B0's, under another arm name

    def control(step=5188, seed=1, **manifest):  # its bpb is its own, and so is its schedule
        return branched("B0@5188", seed, step=step, shift=0.3, manifest=same | manifest)

    analyze.check_baseline([control(), control(seed=2)], fixed, "B0@5188")
    with pytest.raises(ValueError, match="B0@5188/1: branch_parent_step is 4272"):
        analyze.check_baseline([control(step=4272)], fixed, "B0@5188")
    with pytest.raises(ValueError, match="B0@5188/1: grad_clip"):
        analyze.check_baseline([control(grad_clip=0.5)], fixed, "B0@5188")
    with pytest.raises(ValueError, match="B0@5188/9: seed 9"):
        analyze.check_baseline([control(seed=9)], fixed, "B0@5188")


@pytest.mark.parametrize("parent_mix", ["mix-X", None], ids=["another arm", "unrecorded"])
def test_branch_baseline_refuses_a_parent_of_another_mix(tmp_path, parent_mix):
    fixed = json.loads(_fixed_delta(tmp_path).read_text())
    # B0's mix and shards, branched off another arm's checkpoint: no control
    run = branched("B0@5188", 1, step=5188, parent_mix=parent_mix,
                   manifest={"weights_sha256": "mix-B0", "train_shard_set_sha256": "shards-B0"})
    with pytest.raises(ValueError, match=f"B0@5188/1: branch_parent_mix_sha256 is {parent_mix!r}"):
        analyze.check_baseline([run], fixed, "B0@5188")


def _at(arm, seed, step=5188, decay_start=5188, **manifest):
    return branched(arm, seed, step=step, decay_start=decay_start, manifest=manifest)


def test_branched_arm_that_matches_the_control_is_compared():
    runs = [_at("B0@5188", 1), _at("X@5188", 1, shift=-0.02)]
    table = analyze.compare(runs, baseline="B0@5188", delta=DELTA, n_boot=10)
    assert set(table["arm"]) == {"X@5188"}


@pytest.mark.parametrize(("control", "arm", "says"), [
    ({"decay_start": 6000}, {}, r"X@5188/1: decay_start is 5188, that of the baseline B0@5188/1 is 6000"),
    ({}, {"step": 4272}, r"X@5188/1: branch_parent_step is 4272, .*B0@5188/1 is 5188"),
    ({}, {"steps": 6500}, r"X@5188/1: steps is 6500, .*B0@5188/1 is 6103"),
], ids=["control decays later", "arm branched earlier", "arm trains longer"])
def test_branches_not_alike_are_not_compared(control, arm, says):
    runs = [_at("B0@5188", 1, **control), _at("X@5188", 1, **arm)]
    with pytest.raises(ValueError, match=says):
        analyze.compare(runs, baseline="B0@5188", delta=DELTA, n_boot=10)


def test_a_branched_arm_is_not_compared_with_an_unbranched_baseline():
    with pytest.raises(ValueError, match="X@5188/1: branch_parent_step is 5188, that of the baseline B0/1 is None"):
        analyze.compare([plain("B0", 1), _at("X@5188", 1)], delta=DELTA, n_boot=10)


def test_an_unbranched_arm_is_not_compared_with_a_branched_baseline():
    runs = [_at("B0@5188", 1), _at("X@5188", 1), plain("X", 1)]
    with pytest.raises(ValueError, match="X/1: branch_parent_step is None, that of the baseline B0@5188/1 is 5188"):
        analyze.compare(runs, baseline="B0@5188", delta=DELTA, n_boot=10)


def test_fix_delta_needs_seeds_branched_alike():
    with pytest.raises(ValueError, match="B0@5188/3: branch_parent_step is 4272"):
        analyze.fix_delta([_at("B0@5188", 1), _at("B0@5188", 2), _at("B0@5188", 3, step=4272)])


def test_old_delta_without_ns_dtype_still_compares(tmp_path):
    delta = _fixed_delta(tmp_path)
    fixed = json.loads(delta.read_text())
    assert fixed["comparable"].pop("training ns_dtype") == "fp32"
    delta.write_text(json.dumps(fixed))
    runs = [*b0(noise=0.01), make_run("X", 1, shift=-0.02)]
    assert "the δ file predates training ns_dtype" in _compare_cli(tmp_path, delta, runs)["setup"]
    bf16 = [make_run(r.arm, r.seed, noise=0.01, manifest={"ns_dtype": "bf16"}) for r in runs]
    with pytest.raises(ValueError, match="training ns_dtype is 'bf16'"):
        _compare_cli(tmp_path, delta, bf16)


def test_runs_of_another_ns_dtype_are_not_paired():
    with pytest.raises(ValueError, match="ns_dtype"):
        analyze.compare([*b0(), make_run("X", 1, manifest={"ns_dtype": "bf16"})], delta=DELTA)


def test_committed_b0_summaries_are_the_runs_of_the_committed_delta():
    fixed = json.loads(Path("experiments/B0/results/delta.json").read_text(encoding="utf-8"))
    for seed in fixed["seeds"]:
        manifest = json.loads(Path(f"experiments/M4/runs/b0-s{seed}.json").read_text(encoding="utf-8"))
        assert {k: manifest[k] for k in analyze.SAME_IN_ARM} == fixed["baseline_settings"]
        assert manifest["ns_dtype"] == analyze.BEFORE_NS_DTYPE["training ns_dtype"]


# ------------------------------------------------------- the packs a run's mix reads (ruling R-M4-19, 27 Dec 2026)
LANES = {"en": "english", "x": "e6.x", "x.b": "e6.x", "ctl": "e6.ctl"}
EARLIER = {"en": "1" * 64, "x": "2" * 64}


def x_run(seed, shards=EARLIER, set_sha="earlier", arm="X"):
    return make_run(arm, seed, manifest={"train_shard_manifests_sha256": dict(shards), "weights_sha256": "mix-X",
                                         "train_shard_set_sha256": set_sha,
                                         "lane_weights": {"english": 0.9, "e6.x": 0.1}})


def test_seeds_on_a_dataset_with_more_unread_packs_are_compared():
    arm = [x_run(1), x_run(2, EARLIER | {"ctl": "3" * 64}, "later")]
    table = analyze.compare([*b0(), *arm], delta=DELTA, n_boot=10, lanes=LANES)
    assert set(table["seeds"]) == {2}
    with pytest.raises(ValueError, match="X/2: train_shard_set_sha256"):
        analyze.compare([*b0(), *arm], delta=DELTA, n_boot=10)  # without the lanes, the whole set


@pytest.mark.parametrize("later", [EARLIER | {"x.b": "3" * 64}, EARLIER | {"new": "3" * 64}],
                         ids=["another pack read", "a pack of no known lane"])
def test_seeds_that_may_have_read_other_packs_are_refused(later):
    with pytest.raises(ValueError, match="X/2: train_shard_set_sha256"):
        analyze.compare([*b0(), x_run(1), x_run(2, later, "later")], delta=DELTA, n_boot=10, lanes=LANES)


@pytest.mark.parametrize("lanes", [None, LANES], ids=["whole set", "packs read"])
def test_a_pack_name_with_two_hashes_is_refused(lanes):
    changed = EARLIER | {"en": "9" * 64}
    # within an arm, even where the shard set sha says they agree
    with pytest.raises(ValueError, match="train shard 'en'"):
        analyze.compare([*b0(), x_run(1), x_run(2, changed)], delta=DELTA, n_boot=10, lanes=lanes)
    # and between arms
    other = x_run(1, changed, arm="Y")
    with pytest.raises(ValueError, match="train shard 'en'"):
        analyze.compare([*b0(), x_run(1), other], delta=DELTA, n_boot=10, lanes=lanes)


def test_cli_compare_takes_the_lanes_from_pools(tmp_path):
    delta = _fixed_delta(tmp_path)
    runs = [*b0(noise=0.01), x_run(1), x_run(2, EARLIER | {"ctl": "3" * 64}, "later")]
    pools = tmp_path / "pools.json"
    pools.write_text(json.dumps({"shards": [{"split": "train", "name": n, "lane": v} for n, v in LANES.items()]}))
    with pytest.raises(ValueError, match="train_shard_set_sha256"):
        _compare_cli(tmp_path, delta, runs)
    folder = tmp_path / "again"
    for run in runs:
        save_run(folder, run)
    out = tmp_path / "with_pools.csv"
    analyze.main(["--runs-dir", str(folder), "--delta", str(delta), "--pools", str(pools), "--out", str(out),
                  "--n-boot", "1000"])
    assert out.is_file()

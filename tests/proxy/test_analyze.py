"""The δ rule, the paired bootstrap, what may be paired, and the fix-delta and compare CLI."""
import json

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
    full = {"arm": arm, "seed": seed, "platform": "kaggle-t4", "device_name": "Tesla T4", "precision": "fp16",
            "tokenizer_sha256": "t" * 64, "model": {"n_layer": 8}, "params": {"total": 1}, "total_tokens": 100,
            "step_tokens": 10, "steps": 10, "schedule": {"warmup_steps": 1, "decay_start": 8}, "torch": "2.16.0",
            "weights_sha256": f"mix-{arm}", "train_shard_set_sha256": f"shards-{arm}",
            "optim_config": {"muon_lr": 0.006}, "grad_clip": 1.0, "resume_mismatches": [],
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
    base = root / run.arm / f"s{run.seed}"
    (base / "eval").mkdir(parents=True)
    (base / "run_manifest.json").write_text(json.dumps(run.manifest | {"model_sha256": "m"}))
    (base / "eval" / "eval.json").write_text(json.dumps(run.eval_record | {"model_sha256": "m"}))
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

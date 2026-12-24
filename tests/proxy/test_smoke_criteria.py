"""The Mac smoke run's four pass criteria, its resume record and its real-step throughput (Task 11)."""
import json
import math
import subprocess

import pytest

from bda.proxy import analyze, smoke

VOCAB = 65_536
STEPS, STOP = 610, 300
SLICES = ["en_global", "indic.hi", "math"]


def falling(step):
    return 4.0 + (math.log(VOCAB) - 4.0) * math.exp(-(step - 1) / 150)


def curve(loss=falling, steps=STEPS):
    return [{"step": s, "loss": loss(s)} for s in range(1, steps + 1)]


def bpb(value):
    return dict.fromkeys(SLICES, value)


def record(**change):
    return {"uninterrupted_final_loss": 4.2, "resumed_final_loss": 4.2, "stop_after": STOP, "device": "mps",
            "precision": "bf16", "steps_compared": 10, "max_abs_loss_diff": 5e-5, "final_abs_loss_diff": 3e-5,
            "max_abs_loss_diff_all_steps": 6e-4, "tolerance": analyze.SMOKE_RESUME_TOL, "same_batches": True,
            "same_lr": True} | change


def verdict(metrics=None, step0=None, final=None, resume=None):
    return analyze.smoke_verdict(metrics or curve(), step0 or bpb(9.0), final or bpb(4.0), VOCAB, resume or record())


def failed(found):
    return [name for name, check in found["checks"].items() if not check["passed"]]


def test_smoke_verdict():
    found = verdict()
    assert found["passed"] and failed(found) == []
    assert list(found["checks"]) == ["first_loss", "loss_falls", "slices_improve", "resume"]


def test_flat_curve_fails():
    found = verdict(curve(lambda step: math.log(VOCAB)))
    assert not found["passed"] and failed(found) == ["loss_falls"]


def test_drop_under_the_margin_fails():
    small = analyze.SMOKE_MIN_DROP * 0.9
    found = verdict(curve(lambda step: math.log(VOCAB) - (small if step > 100 else 0.0)))
    assert failed(found) == ["loss_falls"]


def test_first_loss_far_from_ln_v_fails():
    off = math.log(VOCAB) + analyze.SMOKE_FIRST_LOSS_TOL + 0.01
    assert failed(verdict(curve(lambda s: off if s == 1 else falling(s)))) == ["first_loss"]


def test_nan_loss_fails():
    assert "loss_falls" in failed(verdict(curve(lambda s: math.nan if s == 400 else falling(s))))


@pytest.mark.parametrize("final", [{**bpb(4.0), "math": math.nan}, {**bpb(4.0), "math": 9.0},
                                   {k: 4.0 for k in SLICES[:-1]}])
def test_a_slice_that_did_not_improve_fails(final):
    found = verdict(final=final)
    assert not found["passed"] and failed(found) == ["slices_improve"]


@pytest.mark.parametrize("change", [{"max_abs_loss_diff": 1.1e-3}, {"max_abs_loss_diff": math.nan},
                                    {"steps_compared": 9}, {"same_batches": False}, {"same_lr": False}])
def test_resume_outside_tolerance_fails(change):
    assert failed(verdict(resume=record(**change))) == ["resume"]


# ------------------------------------------------------------------------------------------------- the run folders
STOPPED = 2
CONTROL = [3.0, 2.5, *[2.0] * 10, 1.0]  # 2 steps of shared history, then 11: 10 compared and one more


def write_run(path, *, resume, losses=CONTROL, seed=1234, tokens=None, lr=1.0, code="c", ckpts=None):
    path.mkdir(parents=True)
    for step, state in ({STOPPED: b"state"} if ckpts is None else ckpts).items():
        (path / f"ckpt_{step}.pt").write_bytes(state)
    (path / "metrics.jsonl").write_text("".join(
        json.dumps({"step": s, "loss": v} | dict.fromkeys(("lr_muon", "lr_adamw"), lr if s > STOPPED else 1.0)) + "\n"
        for s, v in enumerate(losses, 1)))
    (path / "composition.jsonl").write_text("".join(
        json.dumps({"step": s, "pack_tokens": {"a": tokens or 8}}) + "\n" for s in range(1, len(losses) + 1)))
    manifest = {"seed": seed, "args": {"resume": resume}, "device": "mps", "precision": "bf16",
                "total_tokens": len(losses), "weights_sha256": "m", "train_shard_set_sha256": "s",
                "tokenizer_sha256": "t", "code_files_sha256": {"train.py": code}}
    (path / "run_manifest.json").write_text(json.dumps(manifest))
    return path


def pair(tmp_path, **resumed):
    control = write_run(tmp_path / "control", resume=False)
    return control, write_run(tmp_path / "resumed", **{"resume": True} | resumed)


def changed(step, by):
    return [v + by if s == step else v for s, v in enumerate(CONTROL, 1)]


def test_resume_record(tmp_path):
    found = analyze.resume_record(*pair(tmp_path, losses=changed(4, 0.25)), stop_after=STOPPED)
    assert found == {"uninterrupted_final_loss": 1.0, "resumed_final_loss": 1.0, "stop_after": STOPPED,
                     "device": "mps", "precision": "bf16", "steps_compared": 10, "max_abs_loss_diff": 0.25,
                     "final_abs_loss_diff": 0.0, "max_abs_loss_diff_all_steps": 0.25,
                     "tolerance": analyze.SMOKE_RESUME_TOL, "same_batches": True, "same_lr": True}


def test_resume_record_judges_the_next_steps_only(tmp_path):
    found = analyze.resume_record(*pair(tmp_path, losses=changed(13, 0.5)), stop_after=STOPPED)  # the 11th after
    assert found["max_abs_loss_diff"] == 0.0 and found["max_abs_loss_diff_all_steps"] == 0.5
    assert found["final_abs_loss_diff"] == 0.5


@pytest.mark.parametrize("change, key", [({"tokens": 9}, "same_batches"), ({"lr": 0.5}, "same_lr")])
def test_resume_record_sees_other_batches_and_rates(tmp_path, change, key):
    assert analyze.resume_record(*pair(tmp_path, **change), stop_after=STOPPED)[key] is False


@pytest.mark.parametrize("change, match", [({"resume": False}, "not resumed"), ({"seed": 1}, "seed"),
                                           ({"losses": CONTROL[:-1]}, "total_tokens"),
                                           ({"losses": changed(2, 1e-6)}, "checkpoint of"),
                                           ({"code": "other"}, "code_files_sha256"),
                                           ({"ckpts": {}}, "newest checkpoint"),
                                           ({"ckpts": {STOPPED: b"state", STOPPED + 1: b"later"}}, "newest checkpoint"),
                                           ({"ckpts": {STOPPED: b"another state"}}, "not the control's checkpoint")])
def test_resume_record_refuses_another_pair(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        analyze.resume_record(*pair(tmp_path, **change), stop_after=STOPPED)


# --------------------------------------------------------------------------------------------------- the real step
def test_realstep_is_tokens_over_wall_time_after_warmup():
    rows = [{"step": s, "wall_step_s": 100.0 if s <= 20 else (2.0 if s % 2 else 3.0), "step_s": 2.0,
             "optimizer_share": 0.25, "peak_mem_gb": s / 100} for s in range(1, 31)]
    found = smoke.realstep(rows, step_tokens=1000)
    assert found["realstep_tok_s"] == pytest.approx(1000 * 10 / 25.0)
    assert found["step_tok_s"] == pytest.approx(500.0)
    assert found["optimizer_share"] == pytest.approx(0.25)
    assert found["peak_mem_gb"] == pytest.approx(0.30)
    assert (found["first_step"], found["last_step"]) == (21, 30)


# ---------------------------------------------------------------------------------------------------- the command
def test_main_writes_the_verdict_and_the_throughput(tmp_path):
    steps, stop, names = 310, 100, [f"s{i}" for i in range(smoke.SLICES)]
    losses = [falling(s) for s in range(1, steps + 1)]
    for name, resumed in (("control", False), ("resumed", True)):
        run = write_run(tmp_path / "runs" / name, resume=resumed, losses=losses, ckpts={stop: b"state"})
        rows = [{"step": s, "loss": v, "lr_muon": 1.0, "lr_adamw": 1.0, "wall_step_s": 2.0, "step_s": 2.0,
                 "optimizer_share": 0.1, "peak_mem_gb": 10.0} for s, v in enumerate(losses, 1)]
        (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest = json.loads((run / "run_manifest.json").read_text())
        manifest |= {"params": {"total": 5}, "vocab_size": VOCAB, "steps": steps, "step_tokens": 16_384,
                     "args": manifest["args"] | {"rows": 16, "seq_len": 1024}, "model_sha256": "x", "torch": "2.16.0",
                     "schedule": {"warmup_steps": 30, "decay_start": 518}, "ns_dtype": "bf16",
                     "git": {"commit": "a" * 40, "dirty": False}}
        (run / "run_manifest.json").write_text(json.dumps(manifest))
    scored = {"eval_shard_set_sha256": "e", "tokenizer_sha256": "t", "window": 1024, "stride": 512, "device": "mps",
              "precision": "bf16", "model_sha256": "x"}
    for folder, value in ((tmp_path / "runs" / "step0", 9.0), (tmp_path / "runs" / "control" / "eval", 4.0)):
        folder.mkdir(parents=True)
        (folder / "eval.json").write_text(json.dumps(scored))
        (folder / "slices.csv").write_text("slice,bpb\n" + "".join(f"{n},{value}\n" for n in [*names, "pooled"]))
    e0 = tmp_path / "E0" / "results"
    e0.mkdir(parents=True)
    (e0 / "mps_65536.json").write_text(json.dumps({"tok_per_s": 8840.6}))

    out = tmp_path / "out"
    assert smoke.main(["--runs", str(tmp_path / "runs"), "--stop-after", str(stop), "--out", str(out),
                       "--e0", str(e0)]) == 0
    assert json.loads((out / "smoke_mac.json").read_text())["passed"]
    assert json.loads((out / "resume_check.json").read_text()) == json.loads(
        (tmp_path / "runs" / "resume_check.json").read_text())
    assert json.loads((tmp_path / "E0" / "calibration.json").read_text()) == {
        "mac_mps_64k": {"bench_tok_s": 8841, "realstep_tok_s": 8192, "peak_mem_gb": 10.0, "torch": "2.16.0"},
        "kaggle_t4": None}


@pytest.mark.parametrize("source, said", [("AC Power", "on mains power"), ("Battery Power", "on battery power"),
                                          (None, "power source unknown")])
def test_setup_line_reads_the_power_source(monkeypatch, source, said):
    def pmset(args, **kwargs):
        if source is None:
            raise FileNotFoundError("pmset")
        return subprocess.CompletedProcess(args, 0, stdout=f"Now drawing from '{source}'\n -InternalBattery-0\n")

    monkeypatch.setattr(smoke.subprocess, "run", pmset)
    assert smoke.power_state() == said

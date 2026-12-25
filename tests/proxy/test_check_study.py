import json
from pathlib import Path

import pytest

from bda.proxy import check_study


def manifest(arm="B0", seed=1234, **changes):
    return {"arm": arm, "seed": seed, "platform": "kaggle-t4", "device_name": "Tesla T4", "precision": "fp16",
            "torch": "2.16.0+cu126", "ns_dtype": "fp32", "tokenizer_sha256": "a" * 64, "eval_shard_set_sha256": "c" * 64,
            "step_tokens": 16384, "total_tokens": 99_991_552, "model": {"vocab_size": 65536, "n_layer": 8},
            "train_shard_set_sha256": "b" * 64, "weights_sha256": "e" * 64,
            "schedule": {"total_steps": 6103, "decay_start": 5188}, "optim_config": {"muon_lr": 0.006},
            "grad_clip": 1.0, "train_shard_manifests_sha256": {"en": "1" * 64, "hi": "2" * 64}} | changes


def test_check_study_passes_uniform():
    runs = [manifest(seed=s) for s in (1234, 1235, 1236)]
    runs[1]["torch"] = "2.16.1+cu128"  # a patch release or another build is the same minor version
    assert check_study.check_study(runs) == []


def seeds_and_repeat(**changes):
    return [manifest(seed=s) for s in (1234, 1235, 1236)] + [manifest(seed=1236, replica="rep", **changes)]


def test_check_study_allows_a_replica():
    assert check_study.check_study(seeds_and_repeat()) == []


@pytest.mark.parametrize(("key", "value"), [("grad_clip", 0.5), ("train_shard_set_sha256", "d" * 64)])
def test_check_study_checks_a_replica_against_its_twin_only(key, value):
    [error] = check_study.check_study(seeds_and_repeat(**{key: value}))
    assert error.startswith("replica of B0 seed 1236 mixes ") and "B0 seed 1236 [rep]" in error
    # without its twin there is nothing to hold it to, and it says nothing about the arm
    assert check_study.check_study([manifest(), manifest(seed=1236, replica="rep", **{key: value})]) == []


def test_check_study_still_holds_a_replica_to_the_study():
    [error] = check_study.check_study(seeds_and_repeat(device_name="Tesla P100"))
    assert error.startswith("study mixes device_name")


def test_check_study_flags_mixed_platform():
    errors = check_study.check_study([manifest(), manifest(seed=1235, platform="mac-mps")])
    assert len(errors) == 1
    assert "platform" in errors[0] and "mac-mps" in errors[0] and "B0 seed 1235" in errors[0]


STUDY_WIDE = [("device_name", "Tesla P100"), ("precision", "bf16"), ("torch", "2.15.0"),
              ("tokenizer_sha256", "d" * 64), ("eval_shard_set_sha256", "d" * 64), ("step_tokens", 8192),
              ("total_tokens", 9_994_240), ("model", {"vocab_size": 65536, "n_layer": 12})]
PER_ARM = [("train_shard_set_sha256", "d" * 64), ("weights_sha256", "d" * 64),
           ("schedule", {"total_steps": 6103, "decay_start": 4272}), ("optim_config", {"muon_lr": 0.003}),
           ("grad_clip", 0.5)]


@pytest.mark.parametrize(("key", "value"), STUDY_WIDE)
def test_check_study_flags_a_mix_across_arms(key, value):
    errors = check_study.check_study([manifest(), manifest(arm="A1", **{key: value})])
    assert len(errors) == 1 and errors[0].startswith("study mixes ") and key.removesuffix("_sha256") in errors[0]


@pytest.mark.parametrize(("key", "value"), PER_ARM)
def test_check_study_flags_a_mix_within_an_arm_only(key, value):
    errors = check_study.check_study([manifest(), manifest(seed=1235, **{key: value})])
    assert len(errors) == 1 and errors[0].startswith("arm B0 mixes ") and key.removesuffix("_sha256") in errors[0]
    assert check_study.check_study([manifest(), manifest(arm="A1", **{key: value})]) == []


def e6_arms():
    """B0 and an arm that swaps 10% of the tokens to one more source, so it reads another set of shards."""
    b0 = [manifest(seed=s) for s in (1234, 1235)]
    a1 = [manifest(arm="A1", seed=s, train_shard_set_sha256="f" * 64, weights_sha256="9" * 64,
                   train_shard_manifests_sha256={"en": "1" * 64, "hi": "2" * 64, "pib": "3" * 64})
          for s in (1234, 1235)]
    return b0 + a1


def test_check_study_passes_two_arms_on_different_shard_sets():
    assert check_study.check_study(e6_arms()) == []


def test_check_study_flags_a_shard_name_with_two_hashes():
    runs = e6_arms()
    for run in runs[2:]:
        run["train_shard_manifests_sha256"]["hi"] = "7" * 64
    [error] = check_study.check_study(runs)
    assert "shard 'hi'" in error and "A1 seed 1234" in error and "B0 seed 1234" in error


@pytest.mark.parametrize("key", [k for k in manifest() if k not in ("arm", "seed")])
def test_check_study_never_passes_a_run_that_does_not_say(key):
    bare = manifest(seed=1235)
    del bare[key]
    errors = check_study.check_study([manifest(), bare])
    assert any("B0 seed 1235: its summary has no " in e and key.removesuffix("_sha256") in e for e in errors)
    none = check_study.check_study([manifest(seed=1236, **{key: None})])
    assert any("B0 seed 1236" in e for e in none)


def write(root, study, name, content):
    path = root / study / "runs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


def test_cli_checks_each_study_by_itself_and_exits_non_zero_on_any_error(tmp_path, capsys):
    write(tmp_path, "M4", "b0-s1234", manifest())
    write(tmp_path, "M4", "b0-s1235", manifest(seed=1235))
    write(tmp_path, "E9", "s", manifest(platform="mac-mps"))  # another study may use another platform
    assert check_study.main([str(tmp_path)]) == 0
    assert "3 run summaries in 2 studies" in capsys.readouterr().out
    write(tmp_path, "M4", "b0-s1236", manifest(seed=1236, precision="bf16"))
    assert check_study.main([str(tmp_path)]) == 1
    assert "M4: study mixes precision" in capsys.readouterr().out


def test_cli_refuses_a_broken_summary_and_a_missing_folder(tmp_path, capsys):
    write(tmp_path, "M4", "cut", '{"arm": "B0"')
    assert check_study.main([str(tmp_path)]) == 1
    assert "cut.json" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        check_study.main([str(tmp_path / "nowhere")])


def test_cli_passes_with_no_summaries_and_says_so(tmp_path, capsys):
    (tmp_path / "data" / "runs").mkdir(parents=True)
    assert check_study.main([str(tmp_path)]) == 0
    assert "0 run summaries" in capsys.readouterr().out


def test_check_study_flags_torch_minor_mix():
    [error] = check_study.check_study([manifest(torch="2.11.0+cu130"), manifest(seed=1235, torch="2.12.1")])
    assert "torch minor version" in error and "2.11" in error and "2.12" in error


def test_check_study_flags_ns_dtype_mix():
    [error] = check_study.check_study([manifest(), manifest(arm="A1", ns_dtype="fp16")])
    assert error.startswith("study mixes ns_dtype") and "fp32" in error and "A1 seed 1234" in error


def branched(arm, seed=1234, *, parent_step=4272, total=6103, decay_start=5188, **changes):
    return manifest(arm=arm, seed=seed, branch="4" * 64, branch_parent_step=parent_step,
                    schedule={"total_steps": total, "decay_start": decay_start}, **changes)


def test_branch_schedule_errors_names_wrong_control():
    arms = [branched(f"A{i}@4272") for i in (1, 2, 3)]
    wrong = branched("B0@4272", decay_start=4272)
    [error] = check_study.branch_schedule_errors([*arms, wrong])
    assert "decay_start" in error and "B0@4272 seed 1234" in error and "4272" in error and "5188" in error
    assert not any(f"A{i}@4272" in error for i in (1, 2, 3))
    assert check_study.check_study([*arms, wrong]) == [error]
    assert check_study.branch_schedule_errors([*arms, branched("B0@4272")]) == []


@pytest.mark.parametrize(("change", "name"), [({"parent_step": 5188}, "branch_parent_step"),
                                              ({"total": 6000}, "total_steps")])
def test_branch_schedule_errors_checks_the_branch_step_and_the_last_step(change, name):
    [error] = check_study.branch_schedule_errors([branched("A1"), branched("A2"), branched("B0", **change)])
    assert name in error and "B0 seed 1234" in error and "A1" not in error


def test_branch_schedule_errors_names_every_arm_when_no_value_is_the_most_common():
    [error] = check_study.branch_schedule_errors([branched("A1"), branched("B0", decay_start=4272)])
    assert "A1 seed 1234" in error and "B0 seed 1234" in error


def test_branch_schedule_errors_ignores_plain_runs_and_replicas():
    plain = manifest(schedule={"total_steps": 6103, "decay_start": 4272}, branch=None, branch_parent_step=None)
    replica = branched("A1", decay_start=4272, replica="rep")
    assert check_study.branch_schedule_errors([branched("A1"), branched("A2"), plain, replica]) == []


def test_branch_schedule_errors_refuses_a_branch_that_does_not_say_its_step():
    [error] = check_study.branch_schedule_errors([branched("A1"), branched("A2", parent_step=None)])
    assert error == "A2 seed 1234: its summary has no branch_parent_step"


def test_check_study_flags_rebuilt_arm_pool():
    runs = [manifest(arm="e6.x", seed=s, train_shard_manifests_sha256={"e6.x.hi": sha * 64})
            for s, sha in ((1234, "1"), (1235, "2"))]
    [error] = check_study.check_study(runs)
    assert "shard 'e6.x.hi'" in error and "e6.x seed 1234" in error and "e6.x seed 1235" in error


def test_check_study_refuses_repeated_data_a_study_did_not_declare():
    runs = [manifest(max_epochs=4), manifest(seed=1235, max_epochs=1), manifest(seed=1236)]  # none said: 1
    [error] = check_study.check_study(runs)
    assert error.startswith("B0 seed 1234: max_epochs is 4") and "allow_repeat" in error
    assert check_study.check_study(runs, allow_repeat=True) == []


@pytest.mark.parametrize(("declared", "errors"), [(None, 1), ('{"allow_repeat": true}', 0),
                                                  ('{"allow_repeat": false}', 1), ('{"allow_repeat": "true"}', 1),
                                                  ('{"allow_repeat": tr', 2), ("[true]", 2)],
                         ids=["no study.json", "declared", "declined", "a string", "cut off", "not an object"])
def test_cli_reads_allow_repeat_from_the_study_json(tmp_path, capsys, declared, errors):
    write(tmp_path, "E17", "r", manifest(max_epochs=8))
    write(tmp_path, "M4", "b0", manifest())
    if declared is not None:
        (tmp_path / "E17" / "study.json").write_text(declared)
    assert check_study.main([str(tmp_path)]) == bool(errors)
    assert f"2 studies, {errors} errors" in capsys.readouterr().out


def test_committed_studies_pass(capsys):
    assert check_study.main([str(Path(__file__).resolve().parents[2] / "experiments")]) == 0
    assert " 0 run summaries" not in capsys.readouterr().out

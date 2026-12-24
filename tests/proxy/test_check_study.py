import json

import pytest

from bda.proxy import check_study


def manifest(arm="B0", seed=1234, **changes):
    return {"arm": arm, "seed": seed, "platform": "kaggle-t4", "device_name": "Tesla T4", "precision": "fp16",
            "torch": "2.16.0+cu126", "tokenizer_sha256": "a" * 64, "eval_shard_set_sha256": "c" * 64,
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

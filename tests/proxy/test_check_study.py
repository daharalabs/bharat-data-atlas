import json

import pytest

from bda.proxy import check_study


def manifest(arm="B0", seed=1234, **changes):
    return {"arm": arm, "seed": seed, "platform": "kaggle-t4", "precision": "fp16", "torch": "2.16.0+cu126",
            "tokenizer_sha256": "a" * 64, "train_shard_set_sha256": "b" * 64, "eval_shard_set_sha256": "c" * 64,
            "step_tokens": 16384} | changes


def test_check_study_passes_uniform():
    runs = [manifest(seed=s) for s in (1234, 1235, 1236)]
    runs[1]["torch"] = "2.16.1+cu128"  # a patch release or another build is the same minor version
    assert check_study.check_study(runs) == []


def test_check_study_flags_mixed_platform():
    errors = check_study.check_study([manifest(), manifest(seed=1235, platform="mac-mps")])
    assert len(errors) == 1
    assert "platform" in errors[0] and "mac-mps" in errors[0] and "B0 seed 1235" in errors[0]


@pytest.mark.parametrize(("key", "value"), [
    ("precision", "bf16"), ("torch", "2.15.0"), ("tokenizer_sha256", "d" * 64), ("train_shard_set_sha256", "d" * 64),
    ("eval_shard_set_sha256", "d" * 64), ("step_tokens", 8192),
])
def test_check_study_flags_every_mix(key, value):
    errors = check_study.check_study([manifest(), manifest(seed=1235, **{key: value})])
    assert len(errors) == 1 and key.removesuffix("_sha256") in errors[0]


def test_check_study_never_passes_a_run_that_does_not_say():
    bare = manifest(seed=1235)
    del bare["precision"]
    errors = check_study.check_study([manifest(), bare, manifest(seed=1236, eval_shard_set_sha256=None)])
    assert any("precision" in e and "B0 seed 1235" in e for e in errors)
    assert any("eval_shard_set" in e and "B0 seed 1236" in e for e in errors)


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

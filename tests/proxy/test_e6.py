"""E6's analysis: the frozen rule, the top five, words delivered, the curve points and the results CLI."""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bda.proxy import analyze, e6, eval_bpb, train
from bda.proxy.shards import write_shard
from bda.tokenizer.train_bpe import save, train_raw

ROOT = Path(__file__).resolve().parents[2]
POSTED_SHA256 = "71b4db0a9c83cf4429cb7b8cb3d0c382216f46fd17e2bc858a3fb2bb89e9de09"
SLICES = ("agentic_json", "code", "en_global", "en_indian", "india_knowledge", "indic.as", "indic.bn", "indic.gu",
          "indic.hi", "indic.kn", "indic.ml", "indic.mr", "indic.or", "indic.pa", "indic.ta", "indic.te", "indic.ur",
          "math")
ROWS = (*SLICES, "indic_mean", "pooled")


# ----------------------------------------------------------------------------------------------------------- the rule
def table(arm, changes=None, *, seeds=2, band=0.005):
    """A comparison of ``arm``: every row no different, but ``changes``: slice -> delta_mean, its CI 0.001 either side."""
    rows = []
    for name in ROWS:
        mean = (changes or {}).get(name, 0.0)
        low, high = mean - 0.001, mean + 0.001
        rows.append({"arm": arm, "slice": name, "delta_mean": mean, "ci_low": low, "ci_high": high, "seeds": seeds,
                     "verdict": analyze.verdict(mean, low, high, band), "delta_threshold": band, "note": ""})
    return pd.DataFrame(rows, columns=analyze.COLUMNS)


def labelled(frame, targets):
    return e6.label_arms(frame, targets, slices=ROWS)


def label(changes, target="indic_mean"):
    [row] = labelled(table("X", changes), {"X": target}).to_dict("records")
    return row


def test_label_earns():
    row = label({"indic_mean": -0.02})
    assert (row["label"], row["worse_rows"], row["target_verdict"], row["seeds"]) == ("earns", "", "better", 2)
    assert (row["target"], row["target_delta"]) == ("indic_mean", -0.02)
    assert (row["target_ci_low"], row["target_ci_high"]) == pytest.approx((-0.021, -0.019))


def test_label_agentic_only_flagged():
    # agentic_json never vetoes (ruling R-M4-0): the arm earns, and the label and its columns say what got worse
    row = label({"indic_mean": -0.02, "agentic_json": 0.03})
    assert row["label"] == "earns except agentic_json (flagged)"
    assert (row["worse_rows"], row["agentic_verdict"], row["agentic_delta"]) == ("", "worse", 0.03)


def test_label_pooled_does_not_veto():
    row = label({"indic_mean": -0.02, "pooled": 0.03})
    assert (row["label"], row["worse_rows"], row["pooled_verdict"], row["pooled_delta"]) == ("earns", "", "worse", 0.03)
    both = label({"indic_mean": -0.02, "pooled": 0.03, "agentic_json": 0.03})
    assert both["label"] == "earns except agentic_json (flagged)"


@pytest.mark.parametrize("name", [s for s in SLICES if s not in ("agentic_json", "en_indian")] + ["indic_mean"])
def test_every_other_row_vetoes(name):
    row = label({"en_indian": -0.02, name: 0.03}, target="en_indian")
    assert (row["label"], row["worse_rows"]) == ("trade-off", name)


def test_label_tradeoff_and_harms_and_no_gain():
    assert label({"indic_mean": -0.02, "math": 0.02, "code": 0.02})["worse_rows"] == "code;math"
    assert label({"indic_mean": -0.02, "math": 0.02})["label"] == "trade-off"
    assert label({"math": 0.02})["label"] == "harms"
    assert label({"indic_mean": 0.02})["label"] == "harms"  # the target itself got worse
    assert label({"indic_mean": 0.02})["worse_rows"] == ""
    assert label({"indic_mean": 0.02, "math": 0.02})["label"] == "harms"
    assert label({})["label"] == "no gain"
    assert label({"agentic_json": 0.03, "pooled": 0.03})["label"] == "no gain"


def test_better_needs_both_ci_and_delta():
    row = label({"indic_mean": -0.004})  # the CI is below 0, the change is under δ
    assert row["target_ci_high"] < 0
    assert (row["target_verdict"], row["label"]) == ("no difference", "no gain")


@pytest.mark.parametrize(("mean", "low", "high"), [
    (0.02, -0.001, 0.04),  # past δ, but the CI spans 0
    (0.005, 0.004, 0.006),  # exactly +δ, the CI above 0
    (-0.005, -0.006, -0.004),  # exactly -δ, the CI below 0
    (0.02, 0.0, 0.04),  # past δ, the CI touches 0 from above
    (-0.02, -0.04, 0.0),  # past -δ, the CI touches 0 from below
])
def test_verdict_boundaries_are_no_difference(mean, low, high):
    assert analyze.verdict(mean, low, high, 0.005) == "no difference"


def test_label_refuses_a_veto_slice_of_the_delta_file_that_no_arm_has():
    frame = table("X", {"indic_mean": -0.02})
    with pytest.raises(ValueError, match="math"):
        labelled(frame[frame["slice"] != "math"], {"X": "indic_mean"})


def test_labels_keep_the_order_of_the_arm_table():
    both = pd.concat([table("B", {"indic_mean": -0.02}), table("A", {"math": 0.02})])
    found = labelled(both, {"A": "indic_mean", "C": "math", "B": "indic_mean"})
    assert list(found["arm"]) == ["A", "B"] and list(found.columns) == e6.LABEL_COLUMNS


def test_label_refuses_an_unknown_arm_and_a_missing_row():
    with pytest.raises(ValueError, match="no target slice"):
        labelled(table("X"), {"Y": "math"})
    for name in ("math", "indic_mean", "agentic_json", "pooled"):
        short = table("X")
        short = short[short["slice"] != name]
        both = pd.concat([short, table("Y")])  # another arm has the row, so its absence shows
        with pytest.raises(ValueError, match=name):
            labelled(both, {"X": "en_indian", "Y": "en_indian"})
    with pytest.raises(ValueError, match="twice"):
        labelled(pd.concat([table("X"), table("X")]), {"X": "math"})


# ------------------------------------------------------------------------------------------------------------ top five
def test_top_five_order_and_ties():
    deltas = {"a": (-0.01, 0.0), "b": (-0.05, 0.0), "c": (-0.02, 0.001), "d": (-0.02, -0.001), "e": (0.02, -0.1),
              "f": (-0.03, 0.0), "g": (-0.005, 0.0)}
    both = pd.concat([table(arm, {"indic_mean": mean, "pooled": pooled}) for arm, (mean, pooled) in deltas.items()])
    labels = labelled(both, dict.fromkeys(deltas, "indic_mean"))
    assert e6.top_five(labels, both) == ["b", "f", "d", "c", "a"]


def test_top_five_of_fewer_arms_and_of_two_seeds_only():
    one = table("X", {"indic_mean": -0.02})
    assert e6.top_five(labelled(one, {"X": "indic_mean"}), one) == ["X"]
    three = table("X", {"indic_mean": -0.02}, seeds=3)
    with pytest.raises(ValueError, match="before any third seed"):
        e6.top_five(labelled(three, {"X": "indic_mean"}), three)


# --------------------------------------------------------------------------------------------------------------- words
def composition_run(tmp_path, *, steps=2, lines=None, shas=None, lane_tokens=None):
    run = tmp_path / "s1234"
    run.mkdir(parents=True)
    manifest = {"steps": steps, "branch_parent_step": None,
                "train_shard_manifests_sha256": {"x.hi": "h1", "x.bn": "h2", "en": "h3"} | (shas or {})}
    (run / "run_manifest.json").write_text(json.dumps(manifest))
    drawn = lines if lines is not None else [(1, {"en": 90, "x.hi": 10}), (2, {"en": 90, "x.hi": 6, "x.bn": 4})]
    (run / "composition.jsonl").write_text("".join(json.dumps(
        {"step": step, "pack_tokens": packs,
         "lane_tokens": lane_tokens or {"english": packs.get("en", 0),
                                        "e6.x": packs.get("x.hi", 0) + packs.get("x.bn", 0)}}) + "\n"
        for step, packs in drawn))
    return run


def word_pools():
    def row(name, lane, tokens, words, sha):
        return {"split": "train", "name": name, "lane": lane, "tokens": tokens, "manifest_sha256": sha} | (
            {} if words is None else {"words": words})

    return {"shards": [row("en", "english", 1000, None, "h3"), row("x.hi", "e6.x", 100, 50, "h1"),
                       row("x.bn", "e6.x", 200, 50, "h2"), row("x.ta", "e6.x", 100, 10, "h4")]}


def test_words_delivered_from_composition(tmp_path):
    found = e6.words_delivered(composition_run(tmp_path, shas={"x.ta": "h4"}), word_pools(), "e6.x")
    assert found == {"x.hi": {"tokens": 16, "words": 8.0}, "x.bn": {"tokens": 4, "words": 1.0},
                     "x.ta": {"tokens": 0, "words": 0.0}}


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"lines": [(1, {"x.hi": 10})]}, "steps 1 to 2"),
    ({"lines": [(1, {"x.hi": 10}), (1, {"x.hi": 10})]}, "steps 1 to 2"),
    ({"shas": {"x.ta": "h4", "x.hi": "other"}}, "rebuilt"),
    ({"shas": {"x.ta": "h4"}, "lane_tokens": {"e6.x": 7}}, "not the pools"),
    ({"lines": [(1, {"en": 1}), (2, {"en": 1})]}, "nothing from the lane"),
])
def test_words_delivered_refuses(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        e6.words_delivered(composition_run(tmp_path, **kwargs), word_pools(), "e6.x")


def test_words_delivered_refuses_a_lane_without_words(tmp_path):
    run = composition_run(tmp_path)
    with pytest.raises(ValueError, match="no words"):
        e6.words_delivered(run, word_pools(), "english")
    with pytest.raises(ValueError, match="no train pack"):
        e6.words_delivered(run, word_pools(), "e6.y")


# ----------------------------------------------------------------------------------- a tiny study, from real writers
TINY = ["--n-layer", "1", "--d-model", "32", "--n-head", "4", "--ffn-hidden", "64"]
_WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "def", "return", "x", "3.14", "{", "}",
          "আমি", "বাংলায়", "গান", "গাই", "नमस्ते", "दुनिया"]
_TEXT = ["the quick brown fox jumps over the lazy dog, again and again", "আমি বাংলায় গান গাই। আমি বাংলায় কথা বলি।",
         "def f(x):\n    return {'a': x[0] >= 3.14}", "नमस्ते दुनिया 😀 🇮🇳"]
EVAL = {"en_global": "english", "indic.hi": "indic", "indic.bn": "indic", "agentic_json": "agentic"}
B0_PACKS = {"en-a": "english", "code-a": "code", "fineweb-2.hi": "indic"}
ARM, LANE, PACK = "E6-x", "e6.x", "x.hi"
CONTROL, CONTROL_LANE, CONTROL_PACK = "E6-c", "e6.c", "c.hi"
B0_MIX = "name: B0\nlanes: {english: 0.5, code: 0.35, indic: 0.15}\nexact_lane: indic\n"
ARM_MIX = (f"name: {ARM}\nlanes: {{english: 0.45, code: 0.315, indic: 0.135, {LANE}: 0.1}}\nexact_lane: indic\n")
CONTROL_MIX = (f"name: {CONTROL}\nlanes: {{english: 0.45, code: 0.315, indic: 0.135, {CONTROL_LANE}: 0.1}}\n"
               f"exact_lane: indic\n")


def _docs(name, n, rng, words):
    return [(f"{name}-{i}", f"{name} {i}: " + " ".join(rng.choices(_WORDS, k=rng.randint(*words)))) for i in range(n)]


def train_and_score(d, mix, shards, seed, out):
    """A run of 10 steps with its scores and curve points. Only a 100M-token run names checkpoints to keep, so the
    test calls its 1,280 tokens one: steps 7 and 8, as steps 4,272 and 5,188 of a real run."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "BRANCH_RUN_TOKENS", 1280)
        patch.setattr(train, "BRANCH_TOKENS", 896)
        manifest = train.main(["--mix", str(d / mix), "--shards", str(d / shards), "--eval-shards", str(d / "eval"),
                               "--seed", str(seed), "--tokens", "1280", "--rows", "2", "--seq-len", "64", "--device",
                               "cpu", "--out", str(out), "--tokenizer", str(d / "tokenizer.json"), *TINY])
    assert manifest["schedule"]["checkpoint_steps"] == [7, 8]
    eval_bpb.score_run(out, d / "eval", device="cpu")
    for step in manifest["schedule"]["checkpoint_steps"]:
        eval_bpb.score_checkpoint(out, step, d / "eval", device="cpu")


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """B0 (three seeds), one arm and the control (two each), trained and scored with their curve points, δ fixed and
    compared with B0."""
    d = tmp_path_factory.mktemp("e6_study")
    tokenizer = train_raw(_TEXT * 20, 298, 2)
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    tok = save(tokenizer, d / "tokenizer.json")
    rng = random.Random(1)
    for name, lane in EVAL.items():
        write_shard(_docs(name, 105, rng, (2, 5)), tok, d / "eval" / name, pack_id=name, lane=lane, split="eval",
                    source_id=name, lang=None, slice_name=name)
    packs = {}
    for name, lane in (B0_PACKS | {PACK: LANE, CONTROL_PACK: CONTROL_LANE}).items():
        docs = _docs(name, 200, rng, (3, 40))
        folders = [d / "train_e6", *([d / "train_b0"] if name in B0_PACKS else [])]
        for folder in folders:
            info = write_shard(docs, tok, folder / name, pack_id=name, lane=lane, split="train", source_id=name,
                               lang=None)
        packs[name] = {"split": "train", "name": name, "lane": lane, "tokens": info.token_count,
                       "manifest_sha256": info.manifest_sha256} | (
            {"words": sum(len(text.split()) for _, text in docs)} if name not in B0_PACKS else {})
    (d / "B0.yaml").write_text(B0_MIX)
    (d / f"{ARM}.yaml").write_text(ARM_MIX)
    (d / f"{CONTROL}.yaml").write_text(CONTROL_MIX)
    runs = d / "runs"
    for arm, mix, shards, seeds in (("B0", "B0.yaml", "train_b0", (1234, 1235, 1236)),
                                    (ARM, f"{ARM}.yaml", "train_e6", (1234, 1235)),
                                    (CONTROL, f"{CONTROL}.yaml", "train_e6", (1234, 1235))):
        for seed in seeds:
            train_and_score(d, mix, shards, seed, runs / arm / f"s{seed}")

    results = d / "results"
    analyze.main(["--runs-dir", str(runs / "B0"), "--fix-delta", "--out", str(d / "delta.json")])
    analyze.main(["--runs-dir", str(runs), "--delta", str(d / "delta.json"), "--out", str(results / "compare.csv"),
                  "--n-boot", "1000"])
    (results / "pools.json").write_text(json.dumps(
        {"shards": list(packs.values()),
         "arms": [{"id": ARM, "status": "built", "lane": LANE},
                  {"id": "E6-y", "status": "supply_limited", "lane": "e6.y"},
                  {"id": CONTROL, "status": "built", "lane": CONTROL_LANE, "role": "control"}]}))
    (d / "arms.yaml").write_text(yaml.safe_dump(
        [{"id": ARM, "lane": LANE, "target_slice": "indic_mean"},
         {"id": "E6-y", "lane": "e6.y", "target_slice": "indic_mean"},
         {"id": CONTROL, "role": "control", "lane": CONTROL_LANE, "target_slice": None}]))
    return d


def run_main(study, runs, results):
    e6.main(["--runs-dir", str(runs), "--results", str(results), "--delta", str(study / "delta.json"), "--arms",
             str(study / "arms.yaml")])


def copied(study, tmp_path, name="runs"):
    shutil.copytree(study / name, tmp_path / name)
    return tmp_path / name


def arm_manifest(study):
    return json.loads((study / "runs" / ARM / "s1234" / "run_manifest.json").read_text())


def test_main_writes_every_result(study, tmp_path):
    results = copied(study, tmp_path, "results")
    run_main(study, study / "runs", results)
    manifest = arm_manifest(study)
    steps = [*manifest["schedule"]["checkpoint_steps"], manifest["steps"]]

    labels = pd.read_csv(results / "labels.csv", keep_default_na=False)
    assert list(labels["arm"]) == [ARM] and labels["seeds"].tolist() == [2]
    top = json.loads((results / "top5.json").read_text())
    assert (top["top5"], top["seeds"], top["tag"]) == ([ARM], [1234, 1235], "measured")
    assert top["setup"].startswith("measured:") and top["arms"][0]["arm"] == ARM

    words, of_control = pd.read_csv(results / "words.csv").to_dict("records")
    assert (of_control["arm"], of_control["lane"], of_control["seeds"]) == (CONTROL, CONTROL_LANE, 2)
    assert (words["arm"], words["lane"], words["seeds"]) == (ARM, LANE, 2)
    pool = {row["name"]: row for row in json.loads((results / "pools.json").read_text())["shards"]}[PACK]
    drawn = [sum(json.loads(line)["pack_tokens"].get(PACK, 0) for line in
                 (study / "runs" / ARM / f"s{seed}" / "composition.jsonl").read_text().splitlines())
             for seed in (1234, 1235)]
    assert words["tokens"] == pytest.approx(sum(drawn) / 2)
    assert words["words"] == pytest.approx(words["tokens"] * pool["words"] / pool["tokens"])
    assert words["words_per_token"] == pytest.approx(pool["words"] / pool["tokens"])

    curves = pd.read_csv(results / "curves.csv")
    assert list(curves.columns) == e6.CURVE_COLUMNS
    assert sorted(set(curves["step"])) == steps
    assert len(curves) == 7 * len(steps) * (len(EVAL) + 2)  # seven runs; four slices, indic_mean and pooled
    assert set(curves.loc[curves["slice"] == "en_global", "docs"]) == {100}
    assert set(curves.loc[curves["slice"] == "pooled", "docs"]) == {400}
    assert json.loads((results / "e6.json").read_text())["setup"] == json.loads(
        (results / "compare.json").read_text())["setup"]


def test_curves_final_point_is_the_full_scoring_of_the_same_documents(study):
    curves = e6.curves(study / "runs")
    run = study / "runs" / ARM / "s1235"
    manifest = json.loads((run / "run_manifest.json").read_text())
    full = pd.read_csv(run / "eval" / "docs.csv.gz", dtype={"doc_id": str})
    assert len(full) == 420  # 105 a slice, the curve points score the first 100
    subset = full.groupby("slice", sort=False).head(100)
    expected = subset[subset["slice"] == "indic.hi"]
    own = curves[(curves["arm"] == ARM) & (curves["seed"] == 1235)].set_index(["step", "slice"])["bpb"]
    assert own[manifest["steps"], "indic.hi"] == pytest.approx(expected["bits"].sum() / expected["bytes"].sum())
    first = manifest["schedule"]["checkpoint_steps"][0]
    point = pd.read_csv(run / "eval_curve" / f"step_{first}" / "docs.csv.gz")
    assert own[first, "pooled"] == pytest.approx(point["bits"].sum() / point["bytes"].sum())


def kaggle_folder_form(folder):
    """What Kaggle leaves of an uploaded docs.csv.gz."""
    packed = folder / "docs.csv.gz"
    frame = pd.read_csv(packed, dtype={"doc_id": str})
    packed.unlink()
    (folder / "docs.csv").mkdir()
    frame.to_csv(folder / "docs.csv" / "docs.csv.gz.tmp", index=False)


def test_curves_read_kaggle_folder_form_and_points_kept_elsewhere(study, tmp_path):
    runs = copied(study, tmp_path)
    expected = e6.curves(runs)
    for folder in sorted(runs.rglob("eval_curve/step_*")):
        kaggle_folder_form(folder)
    # B0's points as the pilot's output holds them: apart from the runs, found by the run their eval.json names
    for seed in (1234, 1235, 1236):
        (runs / "points" / f"s{seed}").mkdir(parents=True)
        shutil.move(runs / "B0" / f"s{seed}" / "eval_curve", runs / "points" / f"s{seed}" / "eval_curve")
    pd.testing.assert_frame_equal(e6.curves(runs), expected, rtol=1e-12)


def _edit(path, **changes):
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_curves_refuse_missing_and_foreign_points(study, tmp_path):
    runs = copied(study, tmp_path)
    first = json.loads((runs / "B0" / "s1236" / "run_manifest.json").read_text())["schedule"]["checkpoint_steps"][0]
    point = runs / "B0" / "s1236" / "eval_curve" / f"step_{first}"
    kept = (point / "eval.json").read_text()

    for changes, match in (({"run_model_sha256": "0" * 64}, "another run"), ({"docs_per_slice": 3}, "3 documents"),
                           ({"precision": "bf16"}, "precision"), ({"seed": 9}, "no run here")):
        _edit(point / "eval.json", **changes)
        with pytest.raises(ValueError, match=match):
            e6.curves(runs)
        (point / "eval.json").write_text(kept)

    shutil.copytree(point, runs / "again" / "eval_curve" / f"step_{first}")
    with pytest.raises(ValueError, match="two curve points"):
        e6.curves(runs)
    _edit(runs / "again" / "eval_curve" / f"step_{first}" / "eval.json", seed=9)
    with pytest.raises(ValueError, match="no run here"):
        e6.curves(runs)
    shutil.rmtree(runs / "again")
    docs = pd.read_csv(point / "docs.csv.gz", dtype={"doc_id": str})
    docs.assign(doc_id=docs["doc_id"] + "x").to_csv(point / "docs.csv.gz", index=False, compression="gzip")
    with pytest.raises(ValueError, match="not the first"):
        e6.curves(runs)


def test_curves_mark_a_missing_point(study, tmp_path):
    runs = copied(study, tmp_path)
    whole = e6.curves(runs)
    assert set(whole["point"]) == {"scored"}
    shutil.rmtree(runs / "B0" / "s1236" / "eval_curve" / "step_7")
    found = e6.curves(runs)
    gone = (found["arm"] == "B0") & (found["seed"] == 1236) & (found["step"] == 7)
    assert gone.sum() == len(EVAL) + 2 and set(found.loc[gone, "point"]) == {"missing"}
    assert found.loc[gone, "bpb"].isna().all() and (found.loc[gone, "docs"] == 0).all()
    pd.testing.assert_frame_equal(found[~gone], whole[~gone])
    # a run without any point still has its last step, from its full scoring
    for folder in runs.rglob("eval_curve"):
        shutil.rmtree(folder)
    none = e6.curves(runs)
    pd.testing.assert_frame_equal(none[none["step"] == 10], whole[whole["step"] == 10])
    assert set(none.loc[none["step"] != 10, "point"]) == {"missing"}


def run_sh(study, runs, tmp_path):
    env = os.environ | {"PYTHON": sys.executable, "RUNS": str(runs), "RESULTS": str(tmp_path / "results"),
                        "FIGURES": str(tmp_path / "figures"), "DELTA": str(study / "delta.json"),
                        "ARMS": str(study / "arms.yaml")}
    return subprocess.run(["bash", str(ROOT / "experiments" / "E6" / "run.sh")], env=env, capture_output=True,
                          text=True, check=False)


MAIN_OUTPUTS = ("results/compare.csv", "results/compare_control.csv", "results/control.csv", "results/labels.csv", "results/top5.json", "results/words.csv",
                "results/curves.csv", "figures/e6_source_value_light.svg", "figures/e6_source_value.png",
                "figures/e6_curves_light.svg", "figures/e6_curves_dark.svg")


@pytest.mark.parametrize("missing", [False, True])
def test_run_sh_makes_every_result_and_then_fails_for_a_missing_point(study, tmp_path, missing):
    runs = copied(study, tmp_path)
    copied(study, tmp_path, "results")  # for its pools.json
    for name in ("compare.csv", "compare.json"):
        (tmp_path / "results" / name).unlink()
    for name in ("labels.csv", "compare_control.csv", "control.csv", "top5.json", "words.csv", "curves.csv",
                 "e6.json"):
        (tmp_path / "results" / name).unlink(missing_ok=True)
    if missing:
        shutil.rmtree(runs / "B0" / "s1236" / "eval_curve" / "step_7")
        shutil.rmtree(runs / ARM / "s1234" / "eval_curve" / "step_8")

    done = run_sh(study, runs, tmp_path)

    assert [name for name in MAIN_OUTPUTS if not (tmp_path / name).is_file()] == [], done.stderr
    svg = (tmp_path / "figures" / "e6_curves_light.svg").read_text()
    if missing:
        assert done.returncode != 0
        for point in (f"{ARM}/1234 step 8", "B0/1236 step 7"):
            assert point in done.stderr.splitlines()[-1] and point in svg
    else:
        assert done.returncode == 0, done.stderr
        assert "Missing" not in svg


# ----------------------------------------------------------------------- the dilution control (amendment of 26 Dec)
def test_labels_are_against_the_control_with_b0_beside():
    # against B0 the arm pays the 10% it took from B0's lanes (a trade-off); against the control, which pays it too,
    # it earns
    against_b0 = pd.concat([table("X", {"indic_mean": -0.05, "math": 0.012}),
                            table("C", {"math": 0.012, "indic_mean": -0.001})])
    against_control = table("X", {"indic_mean": -0.049})
    [row] = e6.label_study(against_control, against_b0, {"X": "indic_mean"}, slices=ROWS).to_dict("records")
    assert (row["arm"], row["label"], row["worse_rows"], row["target_delta"]) == ("X", "earns", "", -0.049)
    assert (row["b0_label"], row["b0_worse_rows"], row["b0_target_delta"]) == ("trade-off", "math", -0.05)
    assert (row["b0_target_verdict"], row["b0_seeds"]) == ("better", 2)


def scores(study, arm, seed, name):
    docs = pd.read_csv(study / "runs" / arm / f"s{seed}" / "eval" / "docs.csv.gz")
    docs = docs if name == "pooled" else docs[docs["slice"] == name]
    return docs["bits"].sum() / docs["bytes"].sum()


def test_main_labels_each_arm_against_the_control(study, tmp_path):
    results = copied(study, tmp_path, "results")
    run_main(study, study / "runs", results)
    labels = pd.read_csv(results / "labels.csv", keep_default_na=False)
    assert list(labels["arm"]) == [ARM] and list(labels.columns) == e6.STUDY_COLUMNS
    [row] = labels.to_dict("records")

    control = pd.read_csv(results / "compare_control.csv", keep_default_na=False)
    assert set(control["arm"]) == {ARM}  # B0 is not compared with the control, and the control is the baseline
    b0 = pd.read_csv(results / "compare.csv", keep_default_na=False)
    for name in ("en_global", "pooled"):  # paired by seed
        for found, other in ((control, CONTROL), (b0, "B0")):
            [mean] = found[(found["arm"] == ARM) & (found["slice"] == name)]["delta_mean"]
            assert mean == pytest.approx(sum(scores(study, ARM, s, name) - scores(study, other, s, name)
                                             for s in (1234, 1235)) / 2)
    by_slice = control.set_index("slice")
    assert row["target_delta"] == by_slice.loc["indic_mean", "delta_mean"]
    assert row["pooled_delta"] == by_slice.loc["pooled", "delta_mean"]
    assert row["b0_pooled_delta"] == b0[(b0["arm"] == ARM) & (b0["slice"] == "pooled")]["delta_mean"].item()

    # the control: its dilution cost against B0, no label, no rank
    cost = pd.read_csv(results / "control.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(cost, b0[b0["arm"] == CONTROL].reset_index(drop=True))
    top = json.loads((results / "top5.json").read_text())
    assert (top["top5"], top["against"], top["missing_arms"]) == ([ARM], CONTROL, [])
    assert [a["arm"] for a in top["arms"]] == [ARM]
    assert top["arms"][0]["target_delta"] == pytest.approx(row["target_delta"])
    record = json.loads((results / "e6.json").read_text())
    assert record["against"] == CONTROL and CONTROL in record["compare_control_setup"]


@pytest.mark.parametrize(("gone", "says"), [
    ((CONTROL,), f"the control {CONTROL} has no runs"),
    ((f"{CONTROL}/s1235",), f"the control {CONTROL} has no run of seed 1235"),
])
def test_main_refuses_without_the_control_runs(study, tmp_path, gone, says):
    runs, results = copied(study, tmp_path), copied(study, tmp_path, "results")
    run_main(study, runs, results)
    for name in gone:
        shutil.rmtree(runs / name)
    analyze.main(["--runs-dir", str(runs), "--delta", str(study / "delta.json"), "--out",
                  str(results / "compare.csv"), "--n-boot", "1000"])
    for name in ("labels.csv", "compare_control.csv"):
        (results / name).unlink()
    with pytest.raises(SystemExit, match=says):
        run_main(study, runs, results)
    assert not [name for name in ("labels.csv", "top5.json", "compare_control.csv") if (results / name).exists()]


def test_main_refuses_an_arm_table_without_one_control(study, tmp_path):
    results = copied(study, tmp_path, "results")
    arms = yaml.safe_load((study / "arms.yaml").read_text())
    for listed in ([a for a in arms if a["id"] != CONTROL], [*arms, arms[-1] | {"id": "E6-d"}]):
        (tmp_path / "arms.yaml").write_text(yaml.safe_dump(listed))
        with pytest.raises(SystemExit, match="one arm of role control"):
            e6.main(["--runs-dir", str(study / "runs"), "--results", str(results), "--delta",
                     str(study / "delta.json"), "--arms", str(tmp_path / "arms.yaml")])


def test_main_keeps_the_top_five_to_two_seeds(study, tmp_path):
    """A third seed, once run, does not change the ranking it was chosen from."""
    runs, results = copied(study, tmp_path), copied(study, tmp_path, "results")
    run_main(study, runs, results)
    before = json.loads((results / "top5.json").read_text())["arms"]

    train_and_score(study, f"{ARM}.yaml", "train_e6", 1236, runs / ARM / "s1236")
    with pytest.raises(ValueError, match="run analyze again"):
        run_main(study, runs, results)
    analyze.main(["--runs-dir", str(runs), "--delta", str(study / "delta.json"), "--out",
                  str(results / "compare.csv"), "--n-boot", "1000"])
    with pytest.raises(SystemExit, match="no run of seed 1236"):  # the control needs the third seed too
        run_main(study, runs, results)
    train_and_score(study, f"{CONTROL}.yaml", "train_e6", 1236, runs / CONTROL / "s1236")
    analyze.main(["--runs-dir", str(runs), "--delta", str(study / "delta.json"), "--out",
                  str(results / "compare.csv"), "--n-boot", "1000"])
    run_main(study, runs, results)
    assert pd.read_csv(results / "labels.csv")["seeds"].tolist() == [3]
    assert json.loads((results / "top5.json").read_text())["arms"] == before


@pytest.mark.parametrize("later", [1235, 1236], ids=["the second seed, of the top five's two", "the third seed"])
def test_a_seed_on_a_dataset_with_one_more_pack_is_still_that_arm(study, tmp_path, later):
    """A seed run after the dataset gained a pack that no mix here reads is of the arm that ran before (R-M4-19):
    for the labels, and for the top five, which compare two seeds only."""
    runs, results = copied(study, tmp_path), copied(study, tmp_path, "results")
    more = copied(study, tmp_path, "train_e6")
    info = write_shard(_docs("z.hi", 50, random.Random(2), (3, 40)), study / "tokenizer.json", more / "z.hi",
                       pack_id="z.hi", lane="e6.z", split="train", source_id="z", lang=None)
    pools = json.loads((results / "pools.json").read_text())
    pools["shards"].append({"split": "train", "name": "z.hi", "lane": "e6.z", "tokens": info.token_count,
                            "manifest_sha256": info.manifest_sha256})
    (results / "pools.json").write_text(json.dumps(pools))
    for arm in (ARM, CONTROL):
        shutil.rmtree(runs / arm / f"s{later}", ignore_errors=True)
        train_and_score(study, f"{arm}.yaml", more, later, runs / arm / f"s{later}")
    command = ["--runs-dir", str(runs), "--delta", str(study / "delta.json"), "--out", str(results / "compare.csv"),
               "--n-boot", "1000"]
    with pytest.raises(ValueError, match="train_shard_set_sha256"):
        analyze.main(command)
    analyze.main([*command, "--pools", str(results / "pools.json")])
    run_main(study, runs, results)
    assert pd.read_csv(results / "labels.csv")["seeds"].tolist() == [3 if later == 1236 else 2]
    assert json.loads((results / "top5.json").read_text())["top5"] == [ARM]


def test_main_ranks_the_arms_that_ran_and_lists_the_built_ones_that_did_not(study, tmp_path, capsys):
    results = copied(study, tmp_path, "results")
    pools = json.loads((results / "pools.json").read_text())
    pools["arms"].append({"id": "E6-z", "status": "built", "lane": "e6.z"})
    (results / "pools.json").write_text(json.dumps(pools))
    run_main(study, study / "runs", results)
    top = json.loads((results / "top5.json").read_text())
    assert (top["top5"], top["missing_arms"]) == ([ARM], ["E6-z"])
    assert "E6-z" in capsys.readouterr().out


def test_main_removes_a_stale_top_five_it_cannot_rewrite(study, tmp_path, capsys):
    """An arm with one seed of the two cannot be ranked, and leaving it out would rank without it."""
    runs, results = copied(study, tmp_path), copied(study, tmp_path, "results")
    run_main(study, runs, results)
    assert (results / "top5.json").is_file()
    shutil.rmtree(runs / ARM / "s1235")
    analyze.main(["--runs-dir", str(runs), "--delta", str(study / "delta.json"), "--out",
                  str(results / "compare.csv"), "--n-boot", "1000"])
    run_main(study, runs, results)
    assert not (results / "top5.json").exists() and (results / "labels.csv").exists()
    assert f"lacks {ARM}/1235" in capsys.readouterr().out


def test_main_holds_the_baseline_to_the_delta_file(study, tmp_path):
    """B0's scores are those δ was fixed on: one rescored is refused, whatever compare.csv says."""
    runs, results = copied(study, tmp_path), copied(study, tmp_path, "results")
    packed = runs / "B0" / "s1234" / "eval" / "docs.csv.gz"
    docs = pd.read_csv(packed, dtype={"doc_id": str})
    docs.assign(bits=docs["bits"] * 1.01).to_csv(packed, index=False, compression="gzip")
    with pytest.raises(ValueError, match="not the run δ came from"):
        run_main(study, runs, results)


def test_main_refuses_another_delta_file(study, tmp_path):
    results = copied(study, tmp_path, "results")
    _edit(results / "compare.json", delta_sha256="0" * 64)
    with pytest.raises(SystemExit, match="another δ file"):
        run_main(study, study / "runs", results)


# --------------------------------------------------------------------------------------------------- the frozen text
def test_frozen_text_states_the_rule_of_the_code():
    text = (ROOT / "experiments" / "E6" / "frozen.md").read_text(encoding="utf-8")
    assert "`agentic_json` and `pooled` do not veto" in text
    for label_ in (e6.EARNS, e6.FLAGGED, e6.TRADE_OFF, e6.NO_GAIN, e6.HARMS):
        assert f"`{label_}`" in text
    arms = yaml.safe_load((ROOT / "experiments" / "E6" / "arms.yaml").read_text(encoding="utf-8"))
    listed = {target: line for line in text.splitlines() for target in ("indic_mean", "india_knowledge", "en_indian")
              if line.startswith(f"  - `{target}`:")}
    for arm in (a for a in arms if a["included"] and a.get("role") != e6.CONTROL_ROLE):
        assert arm["source"] in listed[arm["target_slice"]]
    delta = ROOT / "experiments" / "B0" / "results" / "delta.json"
    assert hashlib.sha256(delta.read_bytes()).hexdigest() in text


def test_the_amendment_is_dated_and_leaves_the_frozen_text_as_posted():
    text = (ROOT / "experiments" / "E6" / "frozen.md").read_text(encoding="utf-8")
    posted, heading, amendment = text.partition("\n## Amended 26 Dec 2026")
    # the rules as posted on issue #7 before E6-1, byte for byte
    assert hashlib.sha256(posted.encode()).hexdigest() == POSTED_SHA256
    assert heading and "after the E6-1 pilot and before any other arm ran" in amendment
    for stated in ("E6-control-fineweb2", "R-M4-18", "−0.0537", "−0.0384", "0.007", "0.015", "1236"):
        assert stated in amendment, stated

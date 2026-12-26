"""E6's analysis: the frozen rule, the top five, the words each arm delivered and the curve points.

    bash experiments/E6/run.sh   # analyze, then this module, then the figure (bda.figures.source_value)
    python -m bda.proxy.e6 --runs-dir data/runs/E6 --results experiments/E6/results

``--results`` holds ``compare.csv`` and ``compare.json`` of ``bda.proxy.analyze`` (every arm against B0) and the E6
``pools.json``; written there: ``compare_control.csv``, ``labels.csv``, ``control.csv``, ``top5.json``, ``words.csv``,
``curves.csv`` and ``e6.json`` (their setup line).

**The dilution control** (amendment of 26 Dec 2026, ``frozen.md``). Every arm takes 10% of B0's tokens from its other
lanes, so against B0 the other slices get worse whatever the source. The verdicts, labels and top five are therefore of
each source arm against the control (the arm of ``role: control``: the same 10% swap, to more of B0's Indic text), with
``analyze.compare`` as for B0: paired by document and seed, and B0's δ. The columns ``b0_*`` of ``labels.csv`` hold the
comparison with B0 and the label it would give. The control has no label and no rank; its rows against B0
(``control.csv``) are the cost of the dilution. Without a control run of every seed an arm ran, nothing is labelled.

**The rule** (``experiments/E6/frozen.md``). An arm **earns its place** if its target row is ``better`` (the 95% CI of
the paired bootstrap against the control is below 0 and -delta_mean > δ of that row, as ``analyze.verdict`` has it) and
no other row of the veto is ``worse``. The veto is every slice except ``agentic_json``, and ``indic_mean``. ``agentic_json`` (its
documents are not independent, so its interval is too narrow) and ``pooled`` (which includes it) do not veto: both are
reported beside the label, and an arm that earns while ``agentic_json`` is worse is labelled as flagged.

**Top five.** The five arms with the lowest target delta, ties by the ``pooled`` delta, from the runs of seeds 1234 and
1235 only, so that it is the same before and after the third seeds run. A built arm that has not run is left out and
listed (``missing_arms``); while an arm that did run lacks one of the two seeds there is no ``top5.json``, and one an
earlier call wrote is removed.

**Words.** Arms swap tokens, not words: tokens a run drew from each pack of its arm's lane (``composition.jsonl``)
times that pack's words per token (``words / tokens`` of ``pools.json``), the mean over the arm's seeds.

**Curves.** (Against B0, not the control; logged, not part of the rule.) bpb at each checkpoint step and at the last step, on the documents the curve points scored (the first 100 of
each eval slice); the last step's come from the run's full scoring. A curve point belongs to the run its ``eval.json``
names (arm, seed, model sha256), wherever it lies under ``--runs-dir``: B0's were scored from its attached runs. A
point that is not there stops nothing: ``curves.csv`` marks it (``point`` is ``missing``), the curve figure
(``bda.figures.source_curves``) leaves it out and says so, and ``--check-curves``, the last step of ``run.sh``, lists
it and exits non-zero. A point that is there and is not this run's is refused.
"""
import argparse
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd
import yaml

from bda.proxy import CONTROL_ROLE, analyze
from bda.proxy.check_study import pack_lanes
from bda.proxy.eval_bpb import CURVE_DOCS, group_value, slice_groups

NOT_VETOING = ("agentic_json", "pooled")  # reported, never a reason to refuse an arm
EARNS, FLAGGED = "earns", "earns except agentic_json (flagged)"
TRADE_OFF, NO_GAIN, HARMS = "trade-off", "no gain", "harms"
TOP = 5
TOP_SEEDS = (1234, 1235)  # the seeds every arm has before any third seed
BASELINE = "B0"
LABEL_COLUMNS = ["arm", "target", "target_delta", "target_ci_low", "target_ci_high", "target_verdict", "worse_rows",
                 "seeds", "label", "agentic_delta", "agentic_verdict", "pooled_delta", "pooled_verdict"]
# labels.csv: the label against the control, then the same columns against B0
STUDY_COLUMNS = LABEL_COLUMNS + [f"b0_{name}" for name in LABEL_COLUMNS if name not in ("arm", "target")]
WORD_COLUMNS = ["arm", "lane", "seeds", "tokens", "words", "words_per_token"]
CURVE_COLUMNS = ["arm", "seed", "step", "slice", "bpb", "docs", "point"]  # point: scored or missing
RULE = ("every row against the dilution control: earns: target row better (95% CI below 0 and -delta_mean > δ) and no "
        "veto row worse; the veto is every slice except agentic_json, and indic_mean; agentic_json and pooled are "
        "reported and do not veto")
TOP_RULE = (f"the {TOP} arms with the lowest target delta_mean against the control, ties by pooled delta_mean, from "
            f"seeds {' and '.join(map(str, TOP_SEEDS))} only")


# ----------------------------------------------------------------------------------------------------------- the rule
def label_arms(table: pd.DataFrame, targets: Mapping[str, str], *, slices: Iterable[str]) -> pd.DataFrame:
    """One row per arm of ``table`` (``analyze.compare``'s), in the order of ``targets`` (arm -> target slice).
    ``slices`` are those of the δ file: each of them has to be there for every arm, or it could not veto."""
    arms = set(table["arm"])
    if unknown := sorted(arms - set(targets)):
        raise ValueError(f"no target slice for {unknown}: not arms of the arm table")
    every = set(table["slice"]) | set(slices)
    rows = []
    for arm in (a for a in targets if a in arms):
        of_arm = table[table["arm"] == arm]
        if of_arm["slice"].duplicated().any():
            raise ValueError(f"{arm}: a slice is listed twice")
        by_slice = of_arm.set_index("slice")
        # a row that is not there could not veto
        needed = every | {targets[arm], "indic_mean", *NOT_VETOING}
        if missing := sorted(needed - set(by_slice.index)):
            raise ValueError(f"{arm}: the comparison has no row for {missing}")
        target = by_slice.loc[targets[arm]]
        worse = [name for name, verdict in zip(of_arm["slice"], of_arm["verdict"], strict=True)
                 if verdict == "worse" and name not in (*NOT_VETOING, targets[arm])]
        better = target["verdict"] == "better"
        if better:
            label = TRADE_OFF if worse else FLAGGED if by_slice.loc["agentic_json", "verdict"] == "worse" else EARNS
        else:
            label = HARMS if worse or target["verdict"] == "worse" else NO_GAIN
        rows.append({"arm": arm, "target": targets[arm], "target_delta": target["delta_mean"],
                     "target_ci_low": target["ci_low"], "target_ci_high": target["ci_high"],
                     "target_verdict": target["verdict"], "worse_rows": ";".join(worse),
                     "seeds": int(target["seeds"]), "label": label,
                     "agentic_delta": by_slice.loc["agentic_json", "delta_mean"],
                     "agentic_verdict": by_slice.loc["agentic_json", "verdict"],
                     "pooled_delta": by_slice.loc["pooled", "delta_mean"],
                     "pooled_verdict": by_slice.loc["pooled", "verdict"]})
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def label_study(against_control: pd.DataFrame, against_b0: pd.DataFrame, targets: Mapping[str, str], *,
                slices: Iterable[str]) -> pd.DataFrame:
    """``label_arms`` of the source arms against the control, with the same against B0 in the columns ``b0_*``.
    ``targets`` are the source arms'; rows of ``against_b0`` of another arm (the control's) are left out."""
    slices = list(slices)
    labels = label_arms(against_control, targets, slices=slices)
    b0 = label_arms(against_b0[against_b0["arm"].isin(labels["arm"])], targets, slices=slices)
    b0 = b0.drop(columns="target").rename(columns=lambda name: name if name == "arm" else f"b0_{name}")
    return labels.merge(b0, on="arm", how="left", validate="one_to_one")[STUDY_COLUMNS]


def control_of(arms: list[dict]) -> str:
    """The id of the one arm of role ``control`` in the arm table."""
    found = [arm["id"] for arm in arms if arm.get("role") == CONTROL_ROLE]
    if len(found) != 1:
        raise SystemExit(f"the arm table needs one arm of role {CONTROL_ROLE}, which every verdict is against "
                         f"(experiments/E6/frozen.md, amendment of 26 Dec 2026); it has {found}")
    return found[0]


def check_control(runs: list, control: str, runs_dir: Path) -> None:
    """Refuse unless the control has a run of every seed that a source arm ran."""
    seeds = {r.seed for r in runs if r.arm == control}
    wanted: dict[int, list[str]] = {}
    for r in runs:
        if r.arm not in (BASELINE, control):
            wanted.setdefault(r.seed, []).append(r.arm)
    why = "every verdict is against it (experiments/E6/frozen.md, amendment of 26 Dec 2026); nothing was labelled"
    if not seeds:
        raise SystemExit(f"the control {control} has no runs under {runs_dir}: {why}")
    if missing := sorted(set(wanted) - seeds):
        ran = "; ".join(f"seed {seed} was run by {', '.join(sorted(wanted[seed]))}" for seed in missing)
        raise SystemExit(f"the control {control} has no run of seed {', '.join(map(str, missing))} under {runs_dir} "
                         f"({ran}): {why}")


def top_five(labels: pd.DataFrame, table: pd.DataFrame) -> list[str]:
    """The arms for the third seed, from the comparison of two seeds."""
    if other := sorted(labels.loc[labels["seeds"] != len(TOP_SEEDS), "arm"]):
        raise ValueError(f"the top {TOP} come from the table of {len(TOP_SEEDS)} seeds, before any third seed runs: "
                         f"{other} have another number")
    pooled = table[table["slice"] == "pooled"].set_index("arm")["delta_mean"]
    target = labels.set_index("arm")["target_delta"]
    return sorted(labels["arm"], key=lambda arm: (target[arm], pooled[arm], arm))[:TOP]


# -------------------------------------------------------------------------------------------------------------- words
def words_delivered(run_dir: Path, pools: dict, lane: str) -> dict[str, dict]:
    """Pack of ``lane`` -> ``{"tokens", "words"}`` the run in ``run_dir`` drew from it: its ``composition.jsonl``,
    which must hold every step it trained, and the pack's words per token in ``pools``, whose pack must be the one the
    run trained on."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    packs = {row["name"]: row for row in pools["shards"] if row["split"] == "train" and row["lane"] == lane}
    if not packs:
        raise ValueError(f"pools.json has no train pack of the lane {lane}")
    if unworded := sorted(name for name, row in packs.items() if "words" not in row):
        raise ValueError(f"pools.json counts no words of {unworded}")
    lines = (run_dir / "composition.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    first = (manifest.get("branch_parent_step") or 0) + 1
    if [row["step"] for row in rows] != list(range(first, manifest["steps"] + 1)):
        raise ValueError(f"{run_dir}: composition.jsonl does not hold the steps {first} to {manifest['steps']}, one "
                         f"line each")
    drawn = {name: sum(row["pack_tokens"].get(name, 0) for row in rows) for name in packs}
    if not (total := sum(row["lane_tokens"].get(lane, 0) for row in rows)):
        raise ValueError(f"{run_dir}: drew nothing from the lane {lane}")
    if sum(drawn.values()) != total:
        raise ValueError(f"{run_dir}: {total:,} tokens of the lane {lane}, {sum(drawn.values()):,} of its packs in "
                         f"pools.json: not the pools the run drew from")
    for name, row in packs.items():
        found = manifest["train_shard_manifests_sha256"].get(name)
        if found != row["manifest_sha256"]:
            raise ValueError(f"{run_dir}: the run's pack {name} is {found}, that of pools.json "
                             f"{row['manifest_sha256']}: the pools were rebuilt")
    return {name: {"tokens": tokens, "words": tokens * packs[name]["words"] / packs[name]["tokens"]}
            for name, tokens in drawn.items()}


def words_table(runs: list, pools: dict, lanes: Mapping[str, str]) -> pd.DataFrame:
    """One row per arm of ``lanes`` (arm -> its lane) that has runs: the mean over its seeds."""
    rows = []
    for arm, lane in lanes.items():
        of_arm = [words_delivered(r.path, pools, lane) for r in runs if r.arm == arm]
        if not of_arm:
            continue
        tokens, words = (sum(pack[key] for run in of_arm for pack in run.values()) / len(of_arm)
                         for key in ("tokens", "words"))
        rows.append({"arm": arm, "lane": lane, "seeds": len(of_arm), "tokens": tokens, "words": words,
                     "words_per_token": words / tokens})
    return pd.DataFrame(rows, columns=WORD_COLUMNS)


# ------------------------------------------------------------------------------------------------------------- curves
def _curve_points(runs_root: Path) -> dict[tuple[str, int, int], tuple[Path, dict]]:
    """(arm, seed, step) -> (folder, record) of every curve point under ``runs_root``, replicas' left out."""
    points: dict = {}
    for path in sorted(Path(runs_root).rglob("eval_curve/step_*/eval.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("replica"):
            continue
        key = (record["arm"], int(record["seed"]), int(record["step"]))
        if key in points:
            raise ValueError(f"two curve points of {key[0]}/{key[1]} at step {key[2]}: {points[key][0]} and "
                             f"{path.parent}")
        points[key] = (path.parent, record)
    return points


def curves(runs_root: Path) -> pd.DataFrame:
    """bpb of every run under ``runs_root`` at its checkpoint steps and its last, on the curve documents. A step without
    a curve point has its rows all the same, with no bpb and ``point`` ``missing``."""
    runs = analyze.primary(analyze.load_runs(runs_root))
    analyze.check_same_docs(runs)
    points = _curve_points(runs_root)
    wanted = {(r.arm, r.seed, step) for r in runs for step in r.manifest["schedule"]["checkpoint_steps"]
              if step < r.manifest["steps"]}
    if stray := [f"{arm}/{seed} step {step} ({points[arm, seed, step][0]})"
                 for arm, seed, step in sorted(set(points) - wanted)]:
        raise ValueError(f"curve points of no run here: {', '.join(stray)}")

    rows = []
    for run in sorted(runs, key=lambda r: (r.arm, r.seed)):
        # the documents of a curve point: the first of each eval shard, so of each slice as the full scoring lists them
        final = run.docs.groupby("slice", sort=False).head(CURVE_DOCS)
        groups = slice_groups(final["slice"])
        for step in sorted(step for arm, seed, step in wanted if (arm, seed) == (run.arm, run.seed)):
            point = points.get((run.arm, run.seed, step))
            docs = None if point is None else _point_docs(*point, run, final)
            for name, members, agg in groups:
                rows.append({"arm": run.arm, "seed": run.seed, "step": step, "slice": name,
                             "bpb": None if docs is None else group_value(docs, members, agg),
                             "docs": 0 if docs is None else int(docs["slice"].isin(members).sum()),
                             "point": "missing" if docs is None else "scored"})
        for name, members, agg in groups:
            rows.append({"arm": run.arm, "seed": run.seed, "step": run.manifest["steps"], "slice": name,
                         "bpb": group_value(final, members, agg), "docs": int(final["slice"].isin(members).sum()),
                         "point": "scored"})
    return pd.DataFrame(rows, columns=CURVE_COLUMNS).astype({"bpb": float})


def _point_docs(folder: Path, record: dict, run, expected: pd.DataFrame) -> pd.DataFrame:
    """The document scores of the curve point in ``folder``, which must be of ``run``, scored as the run was and on
    ``expected``'s documents."""
    if record["run_model_sha256"] != run.manifest["model_sha256"]:
        raise ValueError(f"{folder}: a curve point of another run of {run.arm}/{run.seed} (model sha256 "
                         f"{record['run_model_sha256']}, the run's is {run.manifest['model_sha256']})")
    if record["docs_per_slice"] != CURVE_DOCS:
        raise ValueError(f"{folder}: {record['docs_per_slice']} documents a slice, not {CURVE_DOCS}")
    for key in analyze.SAME_SCORING:
        if record[key] != run.eval_record[key]:
            raise ValueError(f"{folder}: {key} is {record[key]!r}, that of the run's scores is "
                             f"{run.eval_record[key]!r}")
    docs = analyze.read_docs(analyze.find_docs(folder), record)
    same = ["slice", "doc_id", "bytes", "tokens"]
    if not docs[same].reset_index(drop=True).equals(expected[same].reset_index(drop=True)):
        raise ValueError(f"{folder}: its documents are not the first {CURVE_DOCS} of each slice of the run's scoring")
    return docs


def missing_points(table: pd.DataFrame) -> list[str]:
    """``arm/seed step N`` of every curve point that ``curves.csv`` marks as missing."""
    gone = table.loc[table["point"] == "missing", ["arm", "seed", "step"]].drop_duplicates()
    return [f"{arm}/{seed} step {step}" for arm, seed, step in gone.itertuples(index=False)]


# ---------------------------------------------------------------------------------------------------------------- CLI
def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def _check_table(table: pd.DataFrame, runs: list) -> None:
    """Raise ``ValueError`` unless ``table`` compares the arms and seeds of ``runs``."""
    seeds: dict[str, set] = {}
    for r in runs:
        seeds.setdefault(r.arm, set()).add(r.seed)
    expected = {arm: len(own & seeds.get(BASELINE, set())) for arm, own in seeds.items() if arm != BASELINE}
    found = {arm: int(group.iloc[0]) for arm, group in table.groupby("arm")["seeds"]}
    if found != expected:
        raise ValueError(f"compare.csv is not of these runs (arm: seeds): {found} there, {expected} here; run "
                         f"analyze again")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bda.proxy.e6", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs/E6"))
    parser.add_argument("--results", type=Path, default=Path("experiments/E6/results"))
    parser.add_argument("--delta", type=Path, default=Path("experiments/B0/results/delta.json"))
    parser.add_argument("--arms", type=Path, default=Path("experiments/E6/arms.yaml"))
    parser.add_argument("--check-curves", action="store_true",
                        help="only: exit non-zero if curves.csv in --results marks a missing curve point")
    a = parser.parse_args(argv)
    if a.check_curves:
        if missing := missing_points(pd.read_csv(a.results / "curves.csv")):
            raise SystemExit(f"missing curve points, left out of the curve figure: {', '.join(missing)}")
        return
    top_path = a.results / "top5.json"
    # each rewritten below or not at all: never one of other runs
    for name in ("top5.json", "labels.csv", "compare_control.csv", "control.csv"):
        (a.results / name).unlink(missing_ok=True)

    fixed = json.loads(a.delta.read_text(encoding="utf-8"))
    comparison = json.loads((a.results / "compare.json").read_text(encoding="utf-8"))
    if comparison["delta_sha256"] != hashlib.sha256(a.delta.read_bytes()).hexdigest():
        raise SystemExit(f"{a.results / 'compare.json'}: compared with another δ file than {a.delta}")
    pools = json.loads((a.results / "pools.json").read_text(encoding="utf-8"))
    table = pd.read_csv(a.results / "compare.csv", keep_default_na=False, dtype={"arm": str, "slice": str})
    arms = yaml.safe_load(a.arms.read_text(encoding="utf-8"))
    control = control_of(arms)
    targets = {arm["id"]: arm["target_slice"] for arm in arms if arm["id"] != control}

    runs = analyze.primary(analyze.load_runs(a.runs_dir))
    analyze.check_baseline(runs, fixed, BASELINE)
    _check_table(table, runs)
    check_control(runs, control, a.runs_dir)

    arm_runs = [r for r in runs if r.arm != BASELINE]  # the source arms and the control
    n_boot, boot_seed = comparison["n_boot"], comparison["bootstrap_seed"]
    lanes_of = pack_lanes(pools)  # seeds on datasets that differ in unread packs are one arm (R-M4-19)
    against = analyze.compare(arm_runs, baseline=control, delta=fixed["delta"], n_boot=n_boot, seed=boot_seed,
                              lanes=lanes_of)
    labels = label_study(against, table, targets, slices=fixed["delta"])
    against.to_csv(a.results / "compare_control.csv", index=False)
    labels.to_csv(a.results / "labels.csv", index=False)
    print(f"against the control {control} (b0_label: against B0):")
    print(labels[["arm", "target", "target_delta", "worse_rows", "seeds", "label", "b0_label"]].to_string(index=False))
    cost = table[table["arm"] == control]
    cost.to_csv(a.results / "control.csv", index=False)
    print("the control against B0 (the cost of the dilution; not labelled, not ranked):")
    print(cost[["slice", "delta_mean", "ci_low", "ci_high", "seeds", "verdict"]].to_string(index=False))

    built = [arm["id"] for arm in pools["arms"] if arm["status"] == "built"]
    ran = {r.arm for r in runs}
    not_run = [arm for arm in built if arm not in ran]
    two = [r for r in arm_runs if r.seed in TOP_SEEDS]
    have = {(r.arm, r.seed) for r in two}
    if short := [f"{arm}/{seed}" for arm in sorted(ran - {BASELINE, control}) for seed in TOP_SEEDS
                 if (arm, seed) not in have]:
        print(f"top5.json not written: it needs both seeds of every arm that ran, and lacks {', '.join(short)}")
    else:
        both = analyze.compare(two, baseline=control, delta=fixed["delta"], n_boot=analyze.MIN_BOOT, lanes=lanes_of)
        ranked = label_arms(both, targets, slices=fixed["delta"])  # its intervals are not used: the ranking is of means
        top = top_five(ranked, both)
        _write_json(top_path, {
            "tag": "measured", "setup": analyze.setup_line(two), "rule": TOP_RULE, "seeds": list(TOP_SEEDS),
            "against": control,
            "top5": top, "missing_arms": not_run, "arms": ranked[["arm", "target", "target_delta", "pooled_delta"]].to_dict("records")})
        print(f"top {TOP} (seeds {TOP_SEEDS[0]} and {TOP_SEEDS[1]}): {', '.join(top)}")
        if not_run:
            print(f"built arms that have not run, not in the ranking: {', '.join(not_run)}")

    words = words_table(runs, pools, {arm["id"]: arm["lane"] for arm in arms})
    words.to_csv(a.results / "words.csv", index=False)
    print(words.to_string(index=False))
    points = curves(a.runs_dir)
    points.to_csv(a.results / "curves.csv", index=False)
    if missing := missing_points(points):
        print(f"missing curve points: {', '.join(missing)}")
    _write_json(a.results / "e6.json", {
        "tag": "measured", "setup": comparison["setup"], "rule": RULE, "against": control,
        "compare_control_setup": analyze.setup_line(arm_runs, (n_boot, boot_seed)),
        "b0_columns": "the columns b0_* of labels.csv are against B0; control.csv is the control against B0",
        "words": "tokens drawn from the arm's lane (composition.jsonl) x words per token of each pack (pools.json), "
                 "the mean over seeds; arms swap tokens, not words",
        "curves": f"bpb on the first {CURVE_DOCS} documents of each eval slice", "missing_curve_points": missing})


if __name__ == "__main__":
    main()

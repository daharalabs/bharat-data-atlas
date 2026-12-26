# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/analyze.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: the δ rule replaces the seed-spread verdict; no log-weight fit, best mix or H2; runs carry manifest and eval record.
"""Compare proxy runs, slice by slice, with a paired bootstrap and the δ rule.

    # once, after B0's three seeds and before any arm is read
    python -m bda.proxy.analyze --runs-dir data/runs/B0 --baseline B0 --fix-delta --out experiments/B0/results/delta.json
    # then, for every study
    python -m bda.proxy.analyze --runs-dir data/runs/<study> --baseline B0 --delta experiments/B0/results/delta.json \\
        --out experiments/<study>/results/compare.csv
    # the run-to-run noise: one seed against its repeat (a replica run)
    python -m bda.proxy.analyze --repeat-diff --runs-dir <session>/runs --arm B0 --seed 1236 \\
        --out experiments/B0/results/repeat_diff.json

**Replicas.** A run whose manifest names a ``replica`` is one seed trained once more (``bda.proxy.kaggle``). It is not
a seed of the study: δ and every comparison leave it out, and say so. ``--repeat-diff`` reads it against its twin, the
run of the same arm and seed: bpb of the replica minus that of the run, per slice and pooled. The two must share the
device, precision, torch, code and shard sets, and the rest of what seeds of an arm share.

A run is a folder with ``run_manifest.json`` (from ``bda.proxy.train``) and ``eval/docs.csv.gz`` with ``eval/eval.json``
(from ``bda.proxy.eval_bpb``). Kaggle unpacks an uploaded ``docs.csv.gz``, so ``find_docs`` also takes what it leaves;
a file without the documents and tokens of ``eval.json`` is refused. Runs are paired only if they were trained and
scored the same way (``SAME_TRAINING``, ``SAME_SCORING``: one GPU type and one precision in a study) on the same
documents. A train pack name that two runs both have must be one file. The seeds of one arm also share its mix, train
shards, schedule and optimizer settings (``SAME_IN_ARM``; with ``--pools``, seeds whose datasets differ only in packs
the mix does not read share their train shards, ruling R-M4-19);
between arms those may differ, and the setup line gives each arm's own. Code that changed on a resume, between a branch
and its parent, or was not committed is warned about and named in the setup line.

With ``--delta`` the baseline is the runs δ was fixed on, the very scores, or a branch of them such as ``B0@5188``,
which is held to their settings and to a parent of their mix, but not to their schedule or scores
(``check_baseline``). A branched run is compared only with a baseline branched at the same step, to the same last step
and decaying from the same one (``check_branches``), so never with an unbranched baseline, nor an unbranched run with
a branched one.

For every slice, ``indic_mean`` and ``pooled``:

* **δ** = max(0.005 bpb, 2 x the sample SD of B0's bpb over exactly 3 seeds), written once and used by every study (whose
  baseline may be a branch of B0, such as ``B0@5188``);
* **delta_mean** = the arm's bpb minus B0's, paired by seed and averaged over the shared seeds; negative is better;
* **interval**: the documents of each slice resampled with replacement, the same resample for both arms, each
  document's bits averaged over the shared seeds; the 2.5th and 97.5th percentiles of the arm-minus-B0 difference;
* **verdict**: ``better`` if the interval is below 0 and -delta_mean > δ, ``worse`` if it is above 0 and
  delta_mean > δ, else ``no difference``.

The interval is over documents only; δ is what stands for the seed-to-seed noise. ``--out`` of a comparison gets a
``.json`` of the same name with the setup line of the numbers.

**The Mac smoke run** (Task 11) passes on four checks, ``smoke_verdict``: the first loss is within 0.5 of ln V; the mean
loss of the last 100 steps is at least 1 nat below that of the first 100; every eval slice has a lower bpb after training
than untrained; and a run resumed from the control's own mid-run checkpoint goes on as the control did: each of the next
10 losses within 0.001, the batches and rates of every later step the same. MPS is not bit for bit deterministic, and two
separate runs drift apart by more than a broken resume would show, so the two compared have to share their state: the
resumed one holds the control's own checkpoint and its rows up to there, and runs the same code. ``RESUME_RECORD`` is the
file ``bda.proxy.smoke`` leaves the last check in (``resume_record``).
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import warnings
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from bda.proxy import train
from bda.proxy.check_study import SHARD_SET, SHARDS, pack_lanes, same_packs_read
from bda.proxy.eval_bpb import group_value, slice_groups

DELTA_FLOOR = 0.005  # bpb
B0_SEEDS = 3
SAME_TRAINING = ("platform", "device_name", "precision", "ns_dtype", "tokenizer_sha256", "model", "total_tokens",
                 "step_tokens")
# What a δ file written before it was compared does not hold, with the value of the runs it was fixed on: B0's δ
# predates ns_dtype, and B0's manifests record fp32.
BEFORE_NS_DTYPE = {"training ns_dtype": "fp32"}
BASELINE_TOL = 1e-9  # bpb between a baseline run and its value in the δ file
SAME_SCORING = ("device", "device_name", "precision", "window", "stride", "eval_shard_set_sha256",
                "tokenizer_sha256")
SAME_IN_ARM = ("weights_sha256", "train_shard_set_sha256", "schedule", "optim_config", "grad_clip")
MIN_BOOT = 1_000  # of the CLI
FLAGS = {"agentic_json": "documents not independent: CI optimistic"}  # its documents share tool schemas
SAME_CODE = ("torch", "code_files_sha256", "git")  # of a run and its replica, besides what the seeds of an arm share
COLUMNS = ["arm", "slice", "delta_mean", "ci_low", "ci_high", "seeds", "verdict", "delta_threshold", "note"]
RESUME_RECORD = "resume_check.json"
# The smoke run's pass criteria. Checks 1 to 3 were fixed before the first run. Check 4's first form (separate control,
# tolerance 2 x two-control noise) failed as uninformative; this form was chosen after that failure, committed in
# 911f265, and the scripted run of it is recorded in experiments/B0/results/smoke_mac.json.
SMOKE_FIRST_LOSS_TOL = 0.5  # nats from ln V
SMOKE_WINDOW = 100  # steps of the first and the last mean loss
SMOKE_MIN_DROP = 1.0  # nats the mean loss has to fall between them
SMOKE_RESUME_STEPS = 10  # steps after the resume that are compared
# nats. Over their first 10 steps, MPS runs from a fresh start differed by up to 1.3e-4 (three probe runs) and 2.9e-4 (a
# probe against a full control).
SMOKE_RESUME_TOL = 1e-3
RESUME_SAME = ("seed", "device", "precision", "total_tokens", "weights_sha256", "train_shard_set_sha256",
               "tokenizer_sha256", "code_files_sha256")


# ----------------------------------------------------------------------------------------------------- loading
@dataclass
class Run:
    """One (arm, seed) or its replica: its document scores, its training manifest and the record of its scoring."""

    arm: str
    seed: int
    docs: pd.DataFrame
    manifest: dict
    eval_record: dict
    path: Path | None
    replica: str | None = None  # tag of a same-seed repeat


def _name(arm: str, seed: int, replica: str | None) -> str:
    return f"{arm}/{seed}" + (f" [{replica}]" if replica else "")


def _warn_left_out(names: list[str]) -> None:
    if names:
        warnings.warn(f"replica runs (a seed repeated) left out, they are not seeds of a study: {', '.join(names)}",
                      RuntimeWarning, stacklevel=3)


def primary(runs: list[Run]) -> list[Run]:
    """``runs`` without the replicas, which δ and comparisons never take."""
    _warn_left_out([_name(r.arm, r.seed, r.replica) for r in runs if r.replica])
    return [r for r in runs if not r.replica]


def find_docs(eval_dir: Path) -> Path:
    """The file of document scores in ``eval_dir``: ``docs.csv.gz``, else ``docs.csv``. Kaggle unpacks an uploaded
    ``docs.csv.gz`` into a folder ``docs.csv`` holding one file (``docs.csv.gz.tmp``, plain CSV): that file."""
    packed, plain = eval_dir / "docs.csv.gz", eval_dir / "docs.csv"
    for path in (packed, plain):
        if path.is_file():
            return path
    if plain.is_dir():
        inside = list(plain.iterdir())
        if len(inside) == 1 and inside[0].is_file():
            return inside[0]
    raise ValueError(f"the run is not scored: {packed} is not a file, and {plain} is neither a file nor a folder "
                     f"holding exactly one file")


def read_docs(path: Path, record: dict) -> pd.DataFrame:
    """The document scores of ``path``, gzip or plain by its first bytes whatever its name, which must hold the
    documents and tokens that ``record`` (``eval.json``) counts."""
    with path.open("rb") as file:
        compression = "gzip" if file.read(2) == b"\x1f\x8b" else None
    docs = pd.read_csv(path, compression=compression, dtype={"slice": str, "doc_id": str}, keep_default_na=False)
    found = (len(docs), int(docs["tokens"].sum()))
    if found != (record["docs"], record["tokens"]):
        raise ValueError(f"{path}: {found[0]:,} documents and {found[1]:,} tokens, eval.json records "
                         f"{record['docs']:,} and {record['tokens']:,}: not the file that was scored")
    return docs


def load_runs(runs_dir: Path, arms: set[str] | None = None, *, replicas: bool = False) -> list[Run]:
    """The runs under ``runs_dir``, of ``arms`` only if given. A finished run without the scores of its own model is an
    error, not a run to leave out. Replica runs are left out, unscored ones too, unless ``replicas``."""
    runs, seen, left_out = [], {}, []
    for path in sorted(Path(runs_dir).rglob("run_manifest.json")):
        base = path.parent
        manifest = json.loads(path.read_text(encoding="utf-8"))
        arm, seed, tag = manifest["arm"], int(manifest["seed"]), manifest.get("replica")
        if arms is not None and arm not in arms:
            continue
        if tag and not replicas:
            left_out.append(_name(arm, seed, tag))
            continue
        if (arm, seed, tag) in seen:
            raise ValueError(f"two runs for arm {arm} seed {seed}{f' replica {tag}' if tag else ''}: "
                             f"{seen[arm, seed, tag]} and {base}")
        seen[arm, seed, tag] = base
        record_path = base / "eval" / "eval.json"
        if not record_path.is_file():
            raise ValueError(f"{base}: the run is not scored (no eval/eval.json)")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["model_sha256"] != manifest["model_sha256"]:
            raise ValueError(f"{base}: eval/ holds the scores of another model than the run's model.pt")
        docs = read_docs(find_docs(base / "eval"), record)
        runs.append(Run(arm, seed, docs, manifest, record, base, tag))
    _warn_left_out(left_out)
    if not runs:
        raise ValueError(f"no runs (run_manifest.json) of {sorted(arms) if arms else 'any arm'} under {runs_dir}")
    return runs


def check_same_docs(runs: list[Run]) -> None:
    columns = ["slice", "doc_id", "bytes", "tokens"]
    first = runs[0].docs[columns].reset_index(drop=True)
    for r in runs[1:]:
        if not r.docs[columns].reset_index(drop=True).equals(first):
            raise ValueError(f"{_name(r.arm, r.seed, r.replica)}: its documents (ids, bytes or tokens) differ from those "
                             f"of {_name(runs[0].arm, runs[0].seed, runs[0].replica)}")


def comparable(run: Run) -> dict:
    """What has to be the same in every run of a study."""
    return ({f"training {k}": run.manifest[k] for k in SAME_TRAINING}
            | {f"scoring {k}": run.eval_record[k] for k in SAME_SCORING})


def _check_setup(expected: dict, run: Run, other: str) -> None:
    for key, value in comparable(run).items():
        if expected[key] != value:
            raise ValueError(f"{_name(run.arm, run.seed, run.replica)}: {key} is {value!r}, that of {other} is "
                             f"{expected[key]!r}; "
                             f"these cannot be paired")


def _check_packs(runs: list[Run]) -> None:
    """Raise ``ValueError`` if a train pack name stands for two files in ``runs``: a changed pack."""
    seen: dict[str, tuple[str, str]] = {}
    for r in runs:
        name = _name(r.arm, r.seed, r.replica)
        for pack, sha256 in (r.manifest.get(SHARDS) or {}).items():
            first, of = seen.setdefault(pack, (sha256, name))
            if sha256 != first:
                raise ValueError(f"{name}: train shard {pack!r} is {sha256}, that of {of} is {first}; a pack changed, "
                                 f"these cannot be compared")


def _check_runs(runs: list[Run], lanes: dict[str, str] | None = None) -> None:
    """Raise ``ValueError`` unless ``runs`` can be paired. With ``lanes`` (train pack -> lane), seeds of one arm whose
    train shard sets differ are still one arm if their mix read the same packs (``check_study.read_packs``)."""
    _check_packs(runs)
    first, of_arm = runs[0], {}
    for r in runs:
        _check_setup(comparable(first), r, f"{first.arm}/{first.seed}")
        other = of_arm.setdefault(r.arm, r)
        for key in SAME_IN_ARM:
            if r.manifest[key] != other.manifest[key]:
                if key == SHARD_SET and same_packs_read([other.manifest, r.manifest], lanes):
                    continue
                raise ValueError(f"{r.arm}/{r.seed}: {key} is {r.manifest[key]!r}, that of {other.arm}/{other.seed} is "
                                 f"{other.manifest[key]!r}; these are not seeds of one arm")
    check_same_docs(runs)


def check_baseline(runs: list[Run], fixed: dict, baseline: str) -> None:
    """Raise ``ValueError`` unless the runs of ``baseline`` are those δ was fixed on: their seeds, settings and scores
    are in ``fixed`` (the δ file). A branch of them, ``B0@<step>``, has its own schedule and scores, so it is held to
    their seeds and other settings, to the step of its name and to a parent trained on their mix."""
    branch = re.fullmatch(re.escape(fixed["baseline"]) + r"@(\d+)", baseline)
    if baseline != fixed["baseline"] and not branch:
        raise ValueError(f"baseline {baseline!r}: δ was fixed on {fixed['baseline']}, so the baseline is that or a "
                         f"branch of it ({fixed['baseline']}@<step>)")
    for r in (r for r in runs if r.arm == baseline and not r.replica):
        name = _name(r.arm, r.seed, None)
        if r.seed not in fixed["seeds"]:
            raise ValueError(f"{name}: seed {r.seed} is not one δ was fixed on ({fixed['seeds']})")
        for key in SAME_IN_ARM:
            if not (branch and key == "schedule") and r.manifest[key] != fixed["baseline_settings"][key]:
                raise ValueError(f"{name}: {key} is {r.manifest[key]!r}, that of the runs δ was fixed on is "
                                 f"{fixed['baseline_settings'][key]!r}")
        if branch:
            if (step := r.manifest.get("branch_parent_step")) != int(branch[1]):
                raise ValueError(f"{name}: branch_parent_step is {step}, not the {branch[1]} of the baseline's name")
            # its own mix says nothing of what it was branched off
            mix, ours = r.manifest.get("branch_parent_mix_sha256"), fixed["baseline_settings"]["weights_sha256"]
            if mix != ours:
                raise ValueError(f"{name}: branch_parent_mix_sha256 is {mix!r}, not the mix {ours!r} of the runs δ was "
                                 f"fixed on: not a control of them")
            continue
        groups, expected = slice_groups(r.docs["slice"]), fixed["bpb_by_seed"]
        if differ := sorted({group for group, _, _ in groups} ^ set(expected)):
            raise ValueError(f"{name}: bpb_by_seed of the δ file is of other slices ({differ} on one side only)")
        for group, members, agg in groups:
            value, then = group_value(r.docs, members, agg), expected[group][str(r.seed)]
            if not abs(value - then) <= BASELINE_TOL:  # a NaN is refused too
                raise ValueError(f"{name}: bpb of {group} is {value!r}, bpb_by_seed of the δ file has {then!r}: not "
                                 f"the run δ came from")


def _branch_point(run: Run) -> dict:
    return {"branch_parent_step": run.manifest.get("branch_parent_step"), "steps": run.manifest["steps"],
            "decay_start": run.manifest["schedule"]["decay_start"]}


def check_branches(runs: list[Run], base: list[Run]) -> None:
    """Raise ``ValueError`` unless every run of ``runs`` is branched if and only if the baseline, ``base``, is, and a
    branched one as each run of it, in step and schedule: a control branched or decayed otherwise is no control."""
    for control in base:
        expected = _branch_point(control)
        for r in runs:
            found = _branch_point(r)
            if found["branch_parent_step"] is None and expected["branch_parent_step"] is None:
                continue  # unbranched arms may differ in schedule
            for key, value in found.items():
                if value != expected[key]:
                    raise ValueError(f"{_name(r.arm, r.seed, r.replica)}: {key} is {value!r}, that of the baseline "
                                     f"{_name(control.arm, control.seed, control.replica)} is {expected[key]!r}; "
                                     f"these cannot be compared")


def _code_notes(runs: list[Run]) -> list[str]:
    """Runs whose code, or whose parent's, is not exactly what its commit says: warned about, not refused."""
    found: dict[str, list[str]] = {}
    for r in sorted(runs, key=lambda r: (r.arm, r.seed)):
        name = _name(r.arm, r.seed, r.replica)
        # a branch starts with what its parent recorded and what differs between the two, up to the branch step
        step = r.manifest.get("branch_parent_step")
        for how, key in sorted({("branched from a parent with" if step is not None and m["step"] <= step
                                 else "resumed with", m["key"]) for m in r.manifest["resume_mismatches"]}):
            found.setdefault(f"{how} another {key}", []).append(name)
        parent = r.manifest.get("branch_parent_git")  # B0's checkpoints, and runs before it was recorded, have none
        if step is not None and parent is None:
            found.setdefault("parent git unrecorded", []).append(name)
        elif parent and parent["dirty"]:
            found.setdefault(f"branched from a parent trained with uncommitted changes (commit "
                             f"{parent['commit'][:10]})", []).append(name)
        for when, git in (("trained", r.manifest["git"]), ("scored", r.eval_record["git"])):
            if git["dirty"]:
                found.setdefault(f"uncommitted changes when {when}", []).append(name)
    notes = [f"{what}: {', '.join(names)}" for what, names in found.items()]
    for note in notes:
        warnings.warn(note, RuntimeWarning, stacklevel=3)
    return notes


def _ordered(runs: list[Run]) -> list[Run]:
    return sorted(runs, key=lambda r: (r.arm, r.seed, r.replica or ""))


def _values(runs: list[Run], key: str) -> str:
    """The one value of ``key`` in the manifests, or every value with the runs that have it."""
    found: dict = {}
    for r in _ordered(runs):
        found.setdefault(r.manifest[key], []).append(_name(r.arm, r.seed, r.replica))
    if len(found) == 1:
        return str(next(iter(found)))
    return ", ".join(f"{value} ({', '.join(names)})" for value, names in found.items())


def _arm_clause(arm: str, runs: list[Run], mix_names: dict[str, str]) -> str:
    """The seeds and schedule of ``arm``, whose ``runs`` share them; a branch also says what it was branched from."""
    m = runs[0].manifest
    seeds = ", ".join(f"{r.seed} [{r.replica}]" if r.replica else str(r.seed) for r in runs)
    decay = f"decay from step {m['schedule']['decay_start']}"
    if (step := m.get("branch_parent_step")) is None:
        return f"{arm} seeds {seeds}: {m['steps']} steps, WSD warmup {m['schedule']['warmup_steps']}, {decay}"
    mixes = sorted({r.manifest.get("branch_parent_mix_sha256") or "" for r in runs})
    parents = " or ".join(f"a {mix_names[x]} checkpoint" if x in mix_names
                          else f"a checkpoint of the mix with sha256 {x[:10]}" if x
                          else "a checkpoint of an unrecorded mix" for x in mixes)
    shas = ", ".join(dict.fromkeys(r.manifest["branch"][:10] for r in runs))  # each seed has its own parent
    return (f"{arm} seeds {seeds}: branched at step {step} from {parents} (parent sha256 {shas}), "
            f"{m['steps'] - step} new steps to step {m['steps']}, no warmup, {decay}")


def setup_line(runs: list[Run], bootstrap: tuple[int, int] | None = None) -> str:
    """What the numbers were measured on; ``bootstrap`` is ``(resamples, seed)`` if they have intervals."""
    m, e = runs[0].manifest, runs[0].eval_record
    mix_names = {r.manifest["weights_sha256"]: r.manifest["mix_name"] for r in runs}
    ordered = _ordered(runs)
    arms = "; ".join(_arm_clause(arm, [r for r in ordered if r.arm == arm], mix_names)
                     for arm in sorted({r.arm for r in runs}))
    model = ", ".join(f"{k} {v}" for k, v in m["model"].items())
    docs = runs[0].docs
    commits = sorted({r.manifest["git"]["commit"][:10] for r in runs})
    line = (f"measured: proxy LM ({model}; {m['params']['total']:,} parameters); {m['total_tokens']:,} tokens "
            f"({m['steps']:,} steps of {m['step_tokens']:,}); {arms}; {m['device_name']} ({m['platform']}), "
            f"{m['precision']}, ns_dtype {_values(runs, 'ns_dtype')}, torch {_values(runs, 'torch')}; scored on "
            f"{e['device_name']} in {e['precision']}: {len(docs):,} documents, {int(docs['tokens'].sum()):,} tokens, "
            f"windows of {e['window']}, stride {e['stride']}; eval shard set "
            f"sha256 {e['eval_shard_set_sha256']}; tokenizer sha256 "
            f"{m['tokenizer_sha256']}; code {', '.join(commits)}; {datetime.now(UTC).date().isoformat()}")
    if bootstrap:
        line += (f"; intervals: paired bootstrap over documents, 2.5–97.5 percentile, B={bootstrap[0]}, "
                 f"seed={bootstrap[1]}")
    return "; ".join([line, *_code_notes(runs)])


# --------------------------------------------------------------------------------------------------- bootstrap
def bootstrap_sums(strata, n_boot, seed, chunk=500):
    """strata: {name: (bytes[n], {arm: bits[n]})} -> {name: {"bytes": [B], arm: [B]}} resampled sums.

    The documents of a stratum are resampled with replacement; the same indices serve every arm (paired)."""
    out = {}
    for name, (nbytes, arms) in strata.items():
        n = len(nbytes)
        rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(str(name).encode())]))
        acc = {"bytes": np.empty(n_boot)} | {a: np.empty(n_boot) for a in arms}
        for lo in range(0, n_boot, chunk):
            hi = min(lo + chunk, n_boot)
            idx = rng.integers(0, n, size=(hi - lo, n))
            acc["bytes"][lo:hi] = nbytes[idx].sum(1)
            for a, bits in arms.items():
                acc[a][lo:hi] = bits[idx].sum(1)
        out[name] = acc
    return out


def boot_group(sums, names, arm, agg):
    if agg == "pooled":
        return sum(sums[s][arm] for s in names) / sum(sums[s]["bytes"] for s in names)
    return np.mean([sums[s][arm] / sums[s]["bytes"] for s in names], axis=0)


def seed_stats(vals):
    v = np.asarray(vals, dtype=float)
    return {"mean": float(v.mean()), "half_range": float((v.max() - v.min()) / 2), "spread": float(v.max() - v.min()),
            "sd": statistics.stdev(v.tolist()) if len(v) > 1 else None, "n": len(v),
            "values": [float(x) for x in v]}


# ------------------------------------------------------------------------------------------------------- the rule
def fix_delta(b0_runs: list[Run]) -> dict[str, float]:
    """δ of every slice and group from the baseline's seeds."""
    b0_runs = primary(b0_runs)
    if len(arms := {r.arm for r in b0_runs}) != 1:
        raise ValueError(f"δ comes from the seeds of one arm, the baseline, not {sorted(arms)}")
    if len({r.seed for r in b0_runs}) != B0_SEEDS or len(b0_runs) != B0_SEEDS:
        raise ValueError(f"δ needs exactly {B0_SEEDS} seeds, one run each: got {[r.seed for r in b0_runs]}")
    _check_runs(b0_runs)
    check_branches(b0_runs, b0_runs)
    return {name: max(DELTA_FLOOR, 2 * seed_stats([group_value(r.docs, members, agg) for r in b0_runs])["sd"])
            for name, members, agg in slice_groups(b0_runs[0].docs["slice"])}


def verdict(delta_mean: float, ci_low: float, ci_high: float, band: float) -> str:
    if ci_high < 0 and -delta_mean > band:
        return "better"
    if ci_low > 0 and delta_mean > band:
        return "worse"
    return "no difference"


def _note(name: str, members: list[str]) -> str:
    """The flag of a row: its own, or that of the flagged slices ``pooled`` takes in."""
    if name in FLAGS:
        return FLAGS[name]
    return "; ".join(f"includes {m}: {FLAGS[m]}" for m in members if m in FLAGS)


def compare(runs: list[Run], *, baseline: str = "B0", delta: dict[str, float], n_boot: int = 10_000,
            seed: int = 0, lanes: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per arm and slice or group. ``seeds`` is how many seeds the arm shares with the baseline."""
    runs = primary(runs)
    by_arm: dict[str, dict[int, Run]] = {}
    for r in runs:
        by_arm.setdefault(r.arm, {})[r.seed] = r
    if baseline not in by_arm:
        raise ValueError(f"no runs of the baseline {baseline}")
    arms = sorted(set(by_arm) - {baseline})
    if not arms:
        raise ValueError(f"no arm to compare with {baseline}")
    _check_runs(runs, lanes)
    base = by_arm[baseline]
    check_branches(runs, [base[k] for k in sorted(base)])
    shared = {a: sorted(set(by_arm[a]) & set(base)) for a in arms}
    if alone := [a for a in arms if not shared[a]]:
        raise ValueError(f"{alone}: no seed in common with {baseline}, so they cannot be paired")
    first = runs[0].docs
    groups = slice_groups(first["slice"])
    if missing := [name for name, _, _ in groups if name not in delta]:
        raise ValueError(f"no δ for {missing}: it was fixed on other slices")

    def mean_bits(arm, seeds, sel):
        return np.mean([by_arm[arm][k].docs["bits"].to_numpy() for k in seeds], axis=0)[sel]

    strata = {}
    for name in sorted(set(first["slice"])):
        sel = (first["slice"] == name).to_numpy()
        bits = {}
        for a in arms:
            bits[a, "arm"] = mean_bits(a, shared[a], sel)
            bits[a, "base"] = mean_bits(baseline, shared[a], sel)  # the same seeds as the arm's
        strata[name] = (first["bytes"].to_numpy()[sel].astype(float), bits)
    sums = bootstrap_sums(strata, n_boot, seed)

    rows = []
    for a in arms:
        for name, members, agg in groups:
            delta_mean = float(np.mean([group_value(by_arm[a][k].docs, members, agg)
                                        - group_value(base[k].docs, members, agg) for k in shared[a]]))
            boot = boot_group(sums, members, (a, "arm"), agg) - boot_group(sums, members, (a, "base"), agg)
            low, high = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
            rows.append({"arm": a, "slice": name, "delta_mean": delta_mean, "ci_low": low, "ci_high": high,
                         "seeds": len(shared[a]), "verdict": verdict(delta_mean, low, high, delta[name]),
                         "delta_threshold": delta[name], "note": _note(name, members)})
    return pd.DataFrame(rows, columns=COLUMNS)


# -------------------------------------------------------------------------------------------------- the repeat
def repeat_diff(runs: list[Run], *, arm: str, seed: int) -> dict:
    """bpb of the replica of (``arm``, ``seed``) minus that of the run, per slice and group: one measurement of the
    run-to-run noise. Raises ``ValueError`` unless there is one run and one replica, trained and scored alike."""
    found = [r for r in runs if (r.arm, r.seed) == (arm, seed)]
    plain, again = ([r for r in found if not r.replica], [r for r in found if r.replica])
    if len(plain) != 1:
        raise ValueError(f"{arm}/{seed}: no run (without a replica tag) to compare the replica with")
    if len(again) != 1:
        raise ValueError(f"{arm}/{seed}: needs exactly one replica run, found {[r.replica for r in again]}")
    run, rep = plain[0], again[0]
    name, other = _name(arm, seed, rep.replica), _name(arm, seed, None)
    _check_setup(comparable(run), rep, other)
    for label, a, b in ([(k, run.manifest[k], rep.manifest[k]) for k in (*SAME_IN_ARM, *SAME_CODE)]
                        + [("scoring git", run.eval_record["git"], rep.eval_record["git"])]):
        if a != b:
            raise ValueError(f"{name}: {label} is {b!r}, that of {other} is {a!r}; this is not a repeat")
    check_same_docs([run, rep])
    bpb = {}
    for group, members, agg in slice_groups(run.docs["slice"]):
        first, second = (group_value(r.docs, members, agg) for r in (run, rep))
        bpb[group] = {"run": first, "replica": second, "difference": second - first}
    return {"tag": "measured", "setup": setup_line([run, rep]), "arm": arm, "seed": seed, "replica": rep.replica,
            "difference": "bpb of the replica minus bpb of the run",
            "max_abs_difference": max(abs(row["difference"]) for row in bpb.values()),
            "resumed": [_name(r.arm, r.seed, r.replica) for r in (run, rep) if r.manifest["args"]["resume"]],
            "bpb": bpb}


# ---------------------------------------------------------------------------------------------------- the smoke run
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def resume_record(control: Path, resumed: Path, *, stop_after: int) -> dict:
    """``resume_check.json`` from two finished runs of one setup and code: an uninterrupted ``control`` and one
    ``resumed`` from the control's checkpoint of step ``stop_after``, with the control's logs up to there. The resumed
    run must hold that checkpoint, byte for byte, as its newest one (a resume takes the newest), so it may not have saved
    a later one."""
    paths = [Path(control), Path(resumed)]
    manifests = [json.loads((p / "run_manifest.json").read_text(encoding="utf-8")) for p in paths]
    for path, manifest, is_resumed in zip(paths, manifests, (False, True), strict=True):
        if manifest["args"]["resume"] is not is_resumed:
            raise ValueError(f"{path}: {'was not resumed' if is_resumed else 'is not an uninterrupted run'}")
        if differ := [k for k in RESUME_SAME if manifest[k] != manifests[0][k]]:
            raise ValueError(f"{path}: its {differ} are not those of {paths[0]}")
    ours, theirs = (train.find_checkpoints(p) for p in paths)
    if not theirs or max(theirs) != stop_after:
        raise ValueError(f"{paths[1]}: its newest checkpoint is not that of step {stop_after} (it has "
                         f"{sorted(theirs)}), so it cannot be shown to have gone on from there")
    if stop_after not in ours or train._sha256(ours[stop_after]) != train._sha256(theirs[stop_after]):
        raise ValueError(f"{paths[1]}: its ckpt_{stop_after}.pt is not the control's checkpoint")
    a, b = (_jsonl(p / "metrics.jsonl") for p in paths)
    if a[:stop_after] != b[:stop_after]:
        raise ValueError(f"{paths[1]}: its steps up to {stop_after} are not the control's, so it did not go on from a "
                         f"checkpoint of {paths[0]}")
    a, b = a[stop_after:], b[stop_after:]
    if not a or [r["step"] for r in a] != [r["step"] for r in b]:
        raise ValueError(f"the two runs do not have the same steps after {stop_after}")
    diffs = np.array([abs(x["loss"] - y["loss"]) for x, y in zip(a, b, strict=True)])  # max() of an array keeps a NaN
    batches = [_jsonl(p / "composition.jsonl")[stop_after:] for p in paths]
    return {"uninterrupted_final_loss": a[-1]["loss"], "resumed_final_loss": b[-1]["loss"], "stop_after": stop_after,
            "device": manifests[1]["device"], "precision": manifests[1]["precision"],
            "steps_compared": len(diffs[:SMOKE_RESUME_STEPS]),
            "max_abs_loss_diff": float(diffs[:SMOKE_RESUME_STEPS].max()), "final_abs_loss_diff": float(diffs[-1]),
            "max_abs_loss_diff_all_steps": float(diffs.max()), "tolerance": SMOKE_RESUME_TOL,
            "same_batches": batches[0] == batches[1],
            "same_lr": all(x[k] == y[k] for x, y in zip(a, b, strict=True) for k in ("lr_muon", "lr_adamw"))}


def smoke_verdict(metrics: list[dict], slices_step0: dict, slices_final: dict, vocab: int, resume: dict) -> dict:
    """``{"passed", "checks"}`` of the smoke run: ``metrics`` are the uninterrupted run's rows, ``slices_step0`` and
    ``slices_final`` the bpb of each eval slice (no ``indic_mean`` or ``pooled``) before and after training, and
    ``resume`` the record of ``resume_record``. A NaN anywhere it is read fails its check."""
    losses = np.array([row["loss"] for row in metrics], dtype=float)
    steps = [row["step"] for row in metrics]
    first, last = (float(np.mean(part)) for part in (losses[:SMOKE_WINDOW], losses[-SMOKE_WINDOW:]))
    expected = math.log(vocab)
    same = bool(slices_step0) and set(slices_step0) == set(slices_final)
    drops = {name: slices_step0[name] - slices_final[name] for name in sorted(slices_step0)} if same else {}
    not_lower = sorted(name for name, drop in drops.items() if not (math.isfinite(drop) and drop > 0))
    checks = {
        "first_loss": {"passed": bool(steps and steps[0] == 1 and abs(losses[0] - expected) <= SMOKE_FIRST_LOSS_TOL),
                       "first_loss": float(losses[0]), "ln_vocab": expected, "tolerance": SMOKE_FIRST_LOSS_TOL},
        "loss_falls": {"passed": bool(len(losses) >= 2 * SMOKE_WINDOW and np.isfinite(losses).all()
                                      and first - last >= SMOKE_MIN_DROP),
                       "mean_first": first, "mean_last": last, "drop": first - last, "min_drop": SMOKE_MIN_DROP,
                       "window_steps": SMOKE_WINDOW},
        "slices_improve": {"passed": same and not not_lower, "slices": len(drops), "not_lower": not_lower,
                           "smallest_drop_bpb": min(drops.values()) if drops and not not_lower else None},
        "resume": {"passed": bool(resume["steps_compared"] >= SMOKE_RESUME_STEPS
                                  and resume["max_abs_loss_diff"] <= SMOKE_RESUME_TOL  # False for a NaN
                                  and resume["same_batches"] and resume["same_lr"]), **resume},
    }
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks}


# ---------------------------------------------------------------------------------------------------------- CLI
def _write_repeat_diff(a, out: Path | None) -> None:
    record = repeat_diff(load_runs(a.runs_dir, {a.arm}, replicas=True), arm=a.arm, seed=a.seed)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(record["setup"])
    for name, row in record["bpb"].items():
        print(f"{name}: run {row['run']:.4f}, replica {row['replica']:.4f}, difference {row['difference']:+.4f} bpb")
    if record["resumed"]:
        print(f"resumed during training, so not only run-to-run noise: {', '.join(record['resumed'])}")


def _write_delta(a, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists: δ is written once, before any arm is read")
    runs = load_runs(a.runs_dir, {a.baseline})  # no arm's scores are opened here
    if len(runs) != B0_SEEDS:
        raise SystemExit(f"δ is fixed from {a.baseline}'s {B0_SEEDS} seeds, exactly; found seeds "
                         f"{[r.seed for r in runs]}")
    delta = fix_delta(runs)
    record = {
        "tag": "measured", "setup": setup_line(runs), "baseline": a.baseline, "seeds": sorted(r.seed for r in runs),
        "rule": f"max({DELTA_FLOOR}, 2 x sample SD of bpb over the seeds)", "delta": delta,
        "bpb_by_seed": {name: {str(r.seed): group_value(r.docs, members, agg)
                               for r in sorted(runs, key=lambda r: r.seed)}
                        for name, members, agg in slice_groups(runs[0].docs["slice"])},
        "comparable": comparable(runs[0]), "baseline_settings": {k: runs[0].manifest[k] for k in SAME_IN_ARM},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(record, indent=1) + "\n")
    print(record["setup"])
    for name, value in delta.items():
        print(f"{name}: δ = {value:.4f}")


def _write_comparison(a, out: Path) -> None:
    sidecar, delta_path = out.with_suffix(".json"), Path(a.delta)
    if out.suffix != ".csv" or sidecar.resolve() == delta_path.resolve():
        raise SystemExit(f"--out {out}: give a .csv whose .json is not the δ file")
    fixed = json.loads(delta_path.read_text(encoding="utf-8"))
    runs = load_runs(a.runs_dir)
    assumed = {key: value for key, value in BEFORE_NS_DTYPE.items() if key not in fixed["comparable"]}
    for r in runs:
        _check_setup(assumed | fixed["comparable"], r, "the runs δ was fixed on")
    check_baseline(runs, fixed, a.baseline)
    lanes = pack_lanes(json.loads(Path(a.pools).read_text(encoding="utf-8"))) if a.pools else None
    table = compare(runs, baseline=a.baseline, delta=fixed["delta"], n_boot=a.n_boot, seed=a.seed, lanes=lanes)
    record = {"tag": "measured", "setup": setup_line(runs, (a.n_boot, a.seed)), "baseline": a.baseline, "n_boot": a.n_boot,
              "bootstrap_seed": a.seed, "delta_from": fixed["baseline"], "delta_sha256": hashlib.sha256(delta_path.read_bytes()).hexdigest(),
              "flags": FLAGS}
    for key, value in assumed.items():
        record["setup"] += (f"; the δ file predates {key}: its runs' manifests record {value}, which every run here "
                            f"is held to")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    sidecar.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(record["setup"])
    print(table.to_string(index=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m bda.proxy.analyze", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--baseline", default="B0")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fix-delta", action="store_true", help="write δ from the baseline's seeds")
    mode.add_argument("--delta", help="delta.json: compare every arm with the baseline")
    mode.add_argument("--repeat-diff", action="store_true", help="bpb of a replica minus that of its run")
    p.add_argument("--out", help="with --fix-delta: delta.json; with --delta: the .csv of the comparison; with "
                                 "--repeat-diff: a .json, optional")
    p.add_argument("--pools", help="with --delta: the study's pools.json; seeds of one arm whose train shard sets differ "
                                   "only in packs their mix does not read are then compared")
    p.add_argument("--arm", help="with --repeat-diff: the arm of the run")
    p.add_argument("--n-boot", type=int, default=10_000, help=f"bootstrap resamples, at least {MIN_BOOT:,}")
    p.add_argument("--seed", type=int, help="bootstrap seed (default 0); with --repeat-diff: the seed of the run")
    a = p.parse_args(argv)
    if a.n_boot < MIN_BOOT:
        p.error(f"--n-boot {a.n_boot}: at least {MIN_BOOT:,} resamples")
    if a.repeat_diff:
        if a.arm is None or a.seed is None:
            p.error("--repeat-diff needs --arm and --seed")
        _write_repeat_diff(a, None if a.out is None else Path(a.out))
        return
    if a.out is None:
        p.error("--fix-delta and --delta need --out")
    a.seed = a.seed or 0
    (_write_delta if a.fix_delta else _write_comparison)(a, Path(a.out))


if __name__ == "__main__":
    main()

# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/analyze.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: the δ rule replaces the seed-spread verdict; no log-weight fit, best mix or H2; runs carry manifest and eval record.
"""Compare proxy runs, slice by slice, with a paired bootstrap and the δ rule.

    # once, after B0's three seeds and before any arm is read
    python -m bda.proxy.analyze --runs-dir data/runs/B0 --baseline B0 --fix-delta --out experiments/B0/results/delta.json
    # then, for every study
    python -m bda.proxy.analyze --runs-dir data/runs/<study> --baseline B0 --delta experiments/B0/results/delta.json \\
        --out experiments/<study>/results/compare.csv

A run is a folder with ``run_manifest.json`` (from ``bda.proxy.train``) and ``eval/docs.csv.gz`` with ``eval/eval.json``
(from ``bda.proxy.eval_bpb``). Runs are paired only if they were trained and scored the same way (``SAME_TRAINING``,
``SAME_SCORING``: one GPU type and one precision in a study) on the same documents. The seeds of one arm also share its
mix, train shards, schedule and optimizer settings (``SAME_IN_ARM``); between arms those may differ. Code that changed
on a resume or was not committed is warned about and named in the setup line.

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

``RESUME_RECORD`` is the file the smoke run's resume check leaves for ``smoke_verdict`` (Task 11): JSON with
``uninterrupted_final_loss``, ``resumed_final_loss``, ``stop_after``, ``device`` and ``precision``.
"""
import argparse
import hashlib
import json
import statistics
import warnings
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from bda.proxy.eval_bpb import group_value, slice_groups

DELTA_FLOOR = 0.005  # bpb
B0_SEEDS = 3
SAME_TRAINING = ("platform", "device_name", "precision", "tokenizer_sha256", "model", "total_tokens", "step_tokens")
SAME_SCORING = ("device", "device_name", "precision", "window", "stride", "eval_shard_set_sha256",
                "tokenizer_sha256")
SAME_IN_ARM = ("weights_sha256", "train_shard_set_sha256", "schedule", "optim_config", "grad_clip")
MIN_BOOT = 1_000  # of the CLI
FLAGS = {"agentic_json": "documents not independent: CI optimistic"}  # its documents share tool schemas
COLUMNS = ["arm", "slice", "delta_mean", "ci_low", "ci_high", "seeds", "verdict", "delta_threshold", "note"]
RESUME_RECORD = "resume_check.json"


# ----------------------------------------------------------------------------------------------------- loading
@dataclass
class Run:
    """One (arm, seed): its document scores, its training manifest and the record of its scoring."""

    arm: str
    seed: int
    docs: pd.DataFrame
    manifest: dict
    eval_record: dict
    path: Path | None


def load_runs(runs_dir: Path, arms: set[str] | None = None) -> list[Run]:
    """The runs under ``runs_dir``, of ``arms`` only if given. A finished run without the scores of its own model is an
    error, not a run to leave out."""
    runs, seen = [], {}
    for path in sorted(Path(runs_dir).rglob("run_manifest.json")):
        base = path.parent
        manifest = json.loads(path.read_text(encoding="utf-8"))
        arm, seed = manifest["arm"], int(manifest["seed"])
        if arms is not None and arm not in arms:
            continue
        if (arm, seed) in seen:
            raise ValueError(f"two runs for arm {arm} seed {seed}: {seen[arm, seed]} and {base}")
        seen[arm, seed] = base
        record_path, docs_path = base / "eval" / "eval.json", base / "eval" / "docs.csv.gz"
        if not record_path.is_file() or not docs_path.is_file():
            raise ValueError(f"{base}: the run is not scored (no eval/eval.json and eval/docs.csv.gz)")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["model_sha256"] != manifest["model_sha256"]:
            raise ValueError(f"{base}: eval/ holds the scores of another model than the run's model.pt")
        docs = pd.read_csv(docs_path, dtype={"slice": str, "doc_id": str}, keep_default_na=False)
        runs.append(Run(arm, seed, docs, manifest, record, base))
    if not runs:
        raise ValueError(f"no runs (run_manifest.json) of {sorted(arms) if arms else 'any arm'} under {runs_dir}")
    return runs


def check_same_docs(runs: list[Run]) -> None:
    columns = ["slice", "doc_id", "bytes", "tokens"]
    first = runs[0].docs[columns].reset_index(drop=True)
    for r in runs[1:]:
        if not r.docs[columns].reset_index(drop=True).equals(first):
            raise ValueError(f"{r.arm}/{r.seed}: its documents (ids, bytes or tokens) differ from those of "
                             f"{runs[0].arm}/{runs[0].seed}")


def comparable(run: Run) -> dict:
    """What has to be the same in every run of a study."""
    return ({f"training {k}": run.manifest[k] for k in SAME_TRAINING}
            | {f"scoring {k}": run.eval_record[k] for k in SAME_SCORING})


def _check_setup(expected: dict, run: Run, other: str) -> None:
    for key, value in comparable(run).items():
        if expected[key] != value:
            raise ValueError(f"{run.arm}/{run.seed}: {key} is {value!r}, that of {other} is {expected[key]!r}; "
                             f"these cannot be paired")


def _check_runs(runs: list[Run]) -> None:
    first, of_arm = runs[0], {}
    for r in runs:
        _check_setup(comparable(first), r, f"{first.arm}/{first.seed}")
        other = of_arm.setdefault(r.arm, r)
        for key in SAME_IN_ARM:
            if r.manifest[key] != other.manifest[key]:
                raise ValueError(f"{r.arm}/{r.seed}: {key} is {r.manifest[key]!r}, that of {other.arm}/{other.seed} is "
                                 f"{other.manifest[key]!r}; these are not seeds of one arm")
    check_same_docs(runs)


def _code_notes(runs: list[Run]) -> list[str]:
    """Runs whose code is not exactly what their commit says: warned about, not refused."""
    found: dict[str, list[str]] = {}
    for r in sorted(runs, key=lambda r: (r.arm, r.seed)):
        name = f"{r.arm}/{r.seed}"
        for key in sorted({m["key"] for m in r.manifest["resume_mismatches"]}):
            found.setdefault(f"resumed with another {key}", []).append(name)
        for when, git in (("trained", r.manifest["git"]), ("scored", r.eval_record["git"])):
            if git["dirty"]:
                found.setdefault(f"uncommitted changes when {when}", []).append(name)
    notes = [f"{what}: {', '.join(names)}" for what, names in found.items()]
    for note in notes:
        warnings.warn(note, RuntimeWarning, stacklevel=3)
    return notes


def setup_line(runs: list[Run], bootstrap: tuple[int, int] | None = None) -> str:
    """What the numbers were measured on; ``bootstrap`` is ``(resamples, seed)`` if they have intervals."""
    m, e = runs[0].manifest, runs[0].eval_record
    seeds = "; ".join(f"{arm} seeds {', '.join(str(r.seed) for r in sorted(runs, key=lambda r: r.seed) if r.arm == arm)}"
                      for arm in sorted({r.arm for r in runs}))
    model = ", ".join(f"{k} {v}" for k, v in m["model"].items())
    docs = runs[0].docs
    commits = sorted({r.manifest["git"]["commit"][:10] for r in runs})
    line = (f"measured: proxy LM ({model}; {m['params']['total']:,} parameters); {m['total_tokens']:,} tokens "
            f"({m['steps']:,} steps of {m['step_tokens']:,}); {seeds}; WSD warmup {m['schedule']['warmup_steps']} steps, "
            f"decay from step {m['schedule']['decay_start']}; {m['device_name']} ({m['platform']}), "
            f"{m['precision']}, torch {m['torch']}; scored on {e['device_name']} in {e['precision']}: {len(docs):,} "
            f"documents, {int(docs['tokens'].sum()):,} tokens, windows of {e['window']}, stride {e['stride']}; eval shard set "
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
    if len(arms := {r.arm for r in b0_runs}) != 1:
        raise ValueError(f"δ comes from the seeds of one arm, the baseline, not {sorted(arms)}")
    if len({r.seed for r in b0_runs}) != B0_SEEDS or len(b0_runs) != B0_SEEDS:
        raise ValueError(f"δ needs exactly {B0_SEEDS} seeds, one run each: got {[r.seed for r in b0_runs]}")
    _check_runs(b0_runs)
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
            seed: int = 0) -> pd.DataFrame:
    """One row per arm and slice or group. ``seeds`` is how many seeds the arm shares with the baseline."""
    by_arm: dict[str, dict[int, Run]] = {}
    for r in runs:
        by_arm.setdefault(r.arm, {})[r.seed] = r
    if baseline not in by_arm:
        raise ValueError(f"no runs of the baseline {baseline}")
    arms = sorted(set(by_arm) - {baseline})
    if not arms:
        raise ValueError(f"no arm to compare with {baseline}")
    _check_runs(runs)
    base = by_arm[baseline]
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


# ---------------------------------------------------------------------------------------------------------- CLI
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
    for r in runs:
        _check_setup(fixed["comparable"], r, "the runs δ was fixed on")
    table = compare(runs, baseline=a.baseline, delta=fixed["delta"], n_boot=a.n_boot, seed=a.seed)
    record = {"tag": "measured", "setup": setup_line(runs, (a.n_boot, a.seed)), "baseline": a.baseline, "n_boot": a.n_boot,
              "bootstrap_seed": a.seed, "delta_from": fixed["baseline"], "delta_sha256": hashlib.sha256(delta_path.read_bytes()).hexdigest(),
              "flags": FLAGS}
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
    p.add_argument("--out", required=True, help="with --fix-delta: delta.json; else the .csv of the comparison")
    p.add_argument("--n-boot", type=int, default=10_000, help=f"bootstrap resamples, at least {MIN_BOOT:,}")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    a = p.parse_args(argv)
    if a.n_boot < MIN_BOOT:
        p.error(f"--n-boot {a.n_boot}: at least {MIN_BOOT:,} resamples")
    (_write_delta if a.fix_delta else _write_comparison)(a, Path(a.out))


if __name__ == "__main__":
    main()

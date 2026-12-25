"""Kaggle T4 x 2 session-hours of the studies still to run, and the spec's cut order walked until they fit a budget.

    python -m bda.proxy.budget --plan experiments/budget_plan.yaml --tok-s 12985 --weekly 30 --weeks 6 --reserve 0.10
    # after a batch: the hours spent so far, and the studies (NAME) or runs of a study (NAME=N) already run
    python -m bda.proxy.budget ... --used 16.8 --done "E6 sources=14"

Every figure is an estimate built on ``--tok-s``. Sums are taken over unrounded hours and rounded only when printed.
A run of 100M tokens or more has a GPU to itself and a session takes two; shorter runs are packed on the two GPUs,
largest first, up to ``SHORT_RUN_GPU_CAP_H`` each. A run's own time is ``kaggle.estimate_hours`` plus its study's
``per_run_extra_h``; a session adds ``SESSION_SETUP_H``. ``generation_h`` (session-hours of pool generation) is added
as a low and a high figure.
"""
import argparse
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from bda.proxy.kaggle import GPUS, estimate_hours

SESSION_SETUP_H = 0.1  # clone, install, preflight: B0's sessions took 2.36 and 2.24 h for runs estimated at 2.24 h
SHORT_RUN_GPU_CAP_H = 6.0
LONG_RUN_TOKENS = 100_000_000
CUT_STEPS = (1, 2, 3, 4, 5)  # spec "Run budget", cut order

Hours = tuple[float, float]  # low, high


@dataclass(frozen=True)
class Study:
    name: str
    tier: int
    runs: tuple[int, ...]  # tokens of each run
    per_run_extra_h: float = 0.0
    generation_h: Hours = (0.0, 0.0)
    cut: int | None = None  # the cut-order step that removes it
    cut_runs: tuple[int, ...] | None = None  # the runs that replace ``runs`` at that step; None removes the study


def study_hours(study: Study, tok_s: float) -> Hours:
    def run_hours(tokens: int) -> float:
        return estimate_hours(tokens, tok_s) + study.per_run_extra_h

    runs = sorted(study.runs, reverse=True)
    long = [run_hours(tokens) for tokens in runs if tokens >= LONG_RUN_TOKENS]
    total = sum(max(long[i:i + GPUS]) + SESSION_SETUP_H for i in range(0, len(long), GPUS))
    sessions: list[list[float]] = []  # the hours on each GPU of each short-run session
    for hours in (run_hours(tokens) for tokens in runs if tokens < LONG_RUN_TOKENS):
        gpus = next((s for s in sessions if min(s) + hours <= SHORT_RUN_GPU_CAP_H), None)
        if gpus is None:
            sessions.append(gpus := [0.0] * GPUS)
        gpus[gpus.index(min(gpus))] += hours
    total += sum(max(gpus) + SESSION_SETUP_H for gpus in sessions)
    return total + study.generation_h[0], total + study.generation_h[1]


def load_plan(path: Path) -> list[Study]:
    """The studies of a plan file: ``runs`` runs of ``tokens`` each, or of ``cut_tokens`` each once ``cut`` applies."""
    studies = []
    for entry in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["studies"]:
        entry = dict(entry)
        count, tokens = entry.pop("runs"), entry.pop("tokens")
        cut_tokens = entry.pop("cut_tokens", None)
        study = Study(runs=(tokens,) * count, generation_h=tuple(entry.pop("generation_h", (0.0, 0.0))),
                      cut_runs=None if cut_tokens is None else (cut_tokens,) * count, **entry)
        if study.cut is not None and study.cut not in CUT_STEPS:
            raise ValueError(f"{study.name}: cut {study.cut} is not one of {CUT_STEPS}")
        if study.cut is None and study.cut_runs is not None:
            raise ValueError(f"{study.name}: cut_tokens without a cut")
        if "," in study.name or "=" in study.name or study.name in {s.name for s in studies}:
            raise ValueError(f"{study.name!r}: a study name is unique and has no ',' or '=' (--done)")
        studies.append(study)
    return studies


def _add(hours: Iterable[Hours]) -> Hours:
    hours = list(hours)
    return sum(low for low, _ in hours), sum(high for _, high in hours)


def _total(studies: Iterable[Study], tok_s: float) -> Hours:
    return _add(study_hours(study, tok_s) for study in studies)


def program_hours(studies: Iterable[Study], tok_s: float) -> dict:
    studies = list(studies)
    tiers = {tier: _total((s for s in studies if s.tier == tier), tok_s) for tier in sorted({s.tier for s in studies})}
    return {"tiers": tiers, "total": _total(studies, tok_s)}


def _remaining(studies: list[Study], done: tuple[str, ...]) -> list[Study]:
    """``studies`` without what ``done`` names: a whole study (``NAME``) or N of its runs (``NAME=N``)."""
    by_name = {study.name: study for study in studies}
    finished: dict[str, int] = {}
    for entry in done:
        name, partly, count = entry.partition("=")
        if name not in by_name or name in finished:
            raise ValueError(f"done {entry!r}: unknown or repeated study; the plan has {', '.join(by_name)}")
        runs = len(by_name[name].runs)
        if partly and not (count.isdigit() and 0 < int(count) <= runs):
            raise ValueError(f"done {entry!r}: the number of runs is from 1 to {runs}")
        finished[name] = int(count) if partly else runs
    left = []
    for study in studies:
        n = finished.get(study.name, 0)
        if not n:
            left.append(study)
        elif n < len(study.runs):
            left.append(replace(study, runs=study.runs[n:],
                                cut_runs=None if study.cut_runs is None else study.cut_runs[n:]))
    return left


def _apply_cut(studies: list[Study], step: int) -> list[Study]:
    cut = []
    for study in studies:
        if study.cut != step:
            cut.append(study)
        elif study.cut_runs is not None:
            cut.append(replace(study, runs=study.cut_runs, cut_runs=None, cut=None))
    return cut


def walk_cut_order(studies: Iterable[Study], tok_s: float, *, usable_h: float, done: tuple[str, ...] = ()) -> dict:
    """Applies cuts 1, 2, ... until the high total is at most ``usable_h``. ``held`` is what each cut not applied would
    save; ``slack`` is (usable minus high, usable minus low), negative where the program does not fit."""
    current = _remaining(list(studies), done)
    rows = [{"name": s.name, "tier": s.tier, "runs": len(s.runs), "tokens": s.runs[0], "cut": s.cut,
             "cut_tokens": s.cut_runs[0] if s.cut_runs else None, "hours": study_hours(s, tok_s)} for s in current]
    before = program_hours(current, tok_s)
    steps = [step for step in CUT_STEPS if any(s.cut == step for s in current)]

    def saving(step: int) -> Hours:
        low, high = _total(current, tok_s)
        low_cut, high_cut = _total(_apply_cut(current, step), tok_s)
        return low - low_cut, high - high_cut

    applied = []
    for step in steps:
        if _total(current, tok_s)[1] <= usable_h + 1e-9:
            break
        saved = saving(step)
        current = _apply_cut(current, step)
        applied.append({"cut": step, "saving": saved, "after": _total(current, tok_s)})
    after = _total(current, tok_s)
    taken = [a["cut"] for a in applied]
    return {"rows": rows, "tiers": before["tiers"], "before": before["total"], "steps": applied, "applied": taken,
            "held": {step: saving(step) for step in steps if step not in taken}, "after": after,
            "slack": (usable_h - after[1], usable_h - after[0])}


def _text(hours: Hours) -> str:
    low, high = (f"{value:.2f}" for value in hours)
    return low if low == high else f"{low}–{high}"


def _tokens(tokens: int) -> str:
    return f"{tokens / 1e6:g}M"


def _report(walk: dict, *, tok_s: float, weekly: float, weeks: float, reserve: float, used: float,
            usable: float) -> str:
    lines = [f"Session-hours (estimate) at {tok_s:g} tok/s per GPU, {GPUS} GPUs a session.", "",
             "| Study | Tier | Runs × tokens | Session-h | Cut |", "|---|---|---|---:|---|"]
    for row in walk["rows"]:
        cut = "–" if row["cut"] is None else str(row["cut"])
        if row["cut_tokens"]:
            cut += f" (→ {row['runs']} × {_tokens(row['cut_tokens'])})"
        lines.append(f"| {row['name']} | {row['tier']} | {row['runs']} × {_tokens(row['tokens'])} "
                     f"| {_text(row['hours'])} | {cut} |")
    lines += [f"| Tier {tier} |  |  | {_text(hours)} |  |" for tier, hours in walk["tiers"].items()]
    budget = (f"Budget: {weekly:g} h/week × {weeks:g} weeks × (1 − {reserve:g} reserve) = "
              f"{weekly * weeks * (1 - reserve):.2f}, used {used:.2f}: usable {usable:.2f} session-h.")
    lines += [f"| all |  |  | {_text(walk['before'])} |  |", "", budget]
    lines += [f"After cut {step['cut']} (saves {_text(step['saving'])}): {_text(step['after'])}"
              for step in walk["steps"]]
    held = ", ".join(f"cut {cut} (saves {_text(saving)})" for cut, saving in walk["held"].items())
    needed = (f"needed: {_text(walk['after'])} session-h; slack (usable − high, usable − low) "
              f"{walk['slack'][0]:.2f} and {walk['slack'][1]:.2f}")
    lines += [f"applied: {', '.join(map(str, walk['applied'])) or 'none'}", f"held: {held or 'none'}", needed]
    if walk["slack"][0] < 0:
        lines.append(f"DOES NOT FIT: the high total is over the usable hours by {-walk['slack'][0]:.2f}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=Path, required=True, help="experiments/budget_plan.yaml")
    p.add_argument("--tok-s", type=float, required=True, help="training tokens a second of one GPU")
    p.add_argument("--weekly", type=float, required=True, help="GPU quota, hours a week")
    p.add_argument("--weeks", type=float, required=True)
    p.add_argument("--reserve", type=float, default=0.10, help="share of the quota kept for reruns")
    p.add_argument("--used", type=float, default=0.0, help="session-hours already spent from this budget")
    p.add_argument("--done", default="", help="studies already run, as NAME or NAME=RUNS, comma-separated")
    a = p.parse_args(argv)
    usable = a.weekly * a.weeks * (1 - a.reserve) - a.used
    done = tuple(entry.strip() for entry in a.done.split(",") if entry.strip())
    walk = walk_cut_order(load_plan(a.plan), a.tok_s, usable_h=usable, done=done)
    print(_report(walk, tok_s=a.tok_s, weekly=a.weekly, weeks=a.weeks, reserve=a.reserve, used=a.used, usable=usable))


if __name__ == "__main__":
    main()

"""The proxy's Kaggle T4 x 2 sessions: the training driver, the E0 probe and the files of the private dataset.

Nothing here talks to Kaggle. The kernel scripts under ``experiments/*/kaggle`` install the repository at a pinned
commit and call this module; no batch runs without the owner's approval (``experiments/B0/BATCH_REQUEST.md``).

    # the plan of a session, after checking every shard; writes nothing
    python -m bda.proxy.kaggle --dry-run --input data/B0 --jobs B0:1234,B0:1235,B0:1236 --tok-s 15000 --max-hours 2.5
    # a session: one training process per GPU, then the scores of its eval slices
    python -m bda.proxy.kaggle --input /kaggle/input --work /kaggle/working --jobs B0:1234,B0:1235 \\
        --tok-s 15000 --max-hours 2.5
    # the E0 probe, on both GPUs
    python -m bda.proxy.kaggle --probe --input /kaggle/input --work /kaggle/working --max-hours 0.75
    # the folder to upload as the private dataset (a local copy only)
    python -m bda.proxy.kaggle --stage-dataset data/kaggle/bda-b0-shards --input data/B0
    # E6 (experiments/E6/BATCH_REQUEST.md): the arms' mixes, each run's two curve points, checkpoints pruned after
    python -m bda.proxy.kaggle --input /kaggle/input --work /kaggle/working --mix-dir experiments/E6/arms \
        --jobs E6-sangraha-verified:1234,E6-sangraha-verified:1235 --tok-s 12985 --max-hours 2.5 \
        --curve-steps 4272,5188 --prune-after-score

**Inputs.** A folder with ``shards/{train,eval}``, ``tokenizer.json`` (research use only) and ``pools.json``. Before
anything trains, every shard is read whole (``verify_shard``) and the shards are those ``pools.json`` lists, no more
and no fewer. The list is the one committed in the repository (``experiments/<arm>/results/pools.json``) where there
is one, so the dataset does not vouch for itself. With ``--mix-dir DIR`` a job's mix is ``DIR/<ARM>.yaml`` and the list
is ``DIR/../results/pools.json``, which must be there.

**Jobs.** One run per job, under ``<work>/runs/<arm>/s<seed>``. A job ``ARM:SEED:TAG`` is a replica: the same seed
trained once more, to measure the run-to-run noise (``analyze --repeat-diff``). It is a job of its own, under
``s<seed>-<TAG>``, and its manifest names the tag (``replica``). A run is done only when it has both
``run_manifest.json`` and the scores of that model (``eval/eval.json``); a done run is never run again. A run with a
manifest and no scores is scored; one with checkpoints and no manifest goes on with ``--resume``; one that was killed
before its first checkpoint starts again. Run folders under ``--input`` (earlier sessions' outputs, attached to the
kernel) are copied into ``<work>``, finished ones too, so that this session's output carries them on. Where several
hold one job, a done run is taken, else a trained one, else the one with the furthest checkpoint.

A job that would train and whose mix would wrap a pack (``bda.proxy.capacity``, from the token counts of
``pools.json``) is ``refused``: the report names the pack, its pool and the draw, and the other jobs run.

**Curve points** (``--curve-steps``, each a checkpoint the run keeps, which is checked before anything trains).
After its scores, a run's checkpoints of those steps are scored on the first
``--curve-docs`` documents of each eval shard into ``<work>/runs/<arm>/s<seed>/eval_curve``, and the run is done only
with them. ``--prune-after-score`` then deletes a done run's ``ckpt_*.pt``. ``--score-checkpoints ROOT`` scores the
same points of the finished B0 runs under ``ROOT`` (the attached dataset of B0's runs, never written) into
``<work>/runs/B0/s<seed>/eval_curve``, after the training jobs; a run is matched to them by arm and seed. Points that
an earlier output under ``--input`` already has are copied, not scored again.

**Hours.** A job is estimated at ``tokens / tok_s / 3600`` (the tokens left, for a resumed run) plus 0.1 h, plus 0.02 h
for each curve point. No job
starts if the time passed plus its estimate is over ``max_hours``, and at ``max_hours`` what still runs is stopped,
so that the session ends by itself and keeps its checkpoints. A later session takes up only what is attached to it under
``--input``: without this session's output, its finished runs train again.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from bda.proxy import eval_bpb, train
from bda.proxy.bench import measure_throughput
from bda.proxy.capacity import capacity_report, refuse_wrapping
from bda.proxy.eval_bpb import CURVE_DOCS
from bda.proxy.mixture import MixtureSampler, load_mix
from bda.proxy.model import ModelConfig, ProxyLM, sdpa_backend
from bda.proxy.muon import _orthogonalize
from bda.proxy.shards import ShardInfo, discover_shards, shard_set_sha256, verify_shard

RUN_OVERHEAD_H = 0.1  # per job: starting, checking the shards, checkpoints and scoring
# one curve point, estimate: E0 scored all 9,000 eval documents in 320 to 350 s (measured); a point scores 1,800
CURVE_H = 0.02
BASELINE_ARM = "B0"  # the runs --score-checkpoints scores
SAVE_EVERY = 500  # train.py's default --save-every, which the driver does not change
GPUS = 2
TOKENS = 100_000_000
SHARD_SUFFIXES = (".bin", ".idx.npy", ".docs.parquet", ".json")
MODEL_ARGS = ("n_layer", "d_model", "n_head", "ffn_hidden")
PROBE_STEPS, BENCH_STEPS = 300, 60
CUT_TOK_S, WARN_TOK_S = 15_000, 20_000  # spec "Run budget"
HEARTBEAT_S = 600

_now, _sleep = time.monotonic, time.sleep


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    train._write_atomically(Path(path), lambda tmp: tmp.write_text(json.dumps(value, indent=1) + "\n",
                                                                   encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------ the plan
@dataclass(frozen=True)
class Job:
    arm: str
    mix: str  # path of its mix yaml
    seed: int
    tokens: int
    replica: str | None = None  # tag of a same-seed repeat; None for a normal run

    def __post_init__(self):
        if self.replica is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", self.replica):
            raise ValueError(f"replica tag {self.replica!r}: letters, digits, '_' and '-' only (it names a folder)")

    @property
    def folder(self) -> str:
        """Its run folder under ``runs/<arm>``."""
        return f"s{self.seed}" + (f"-{self.replica}" if self.replica else "")


def _label(arm: str, seed: int, replica: str | None) -> str:
    return f"{arm} seed {seed}" + (f" [{replica}]" if replica else "")


def estimate_hours(tokens: int, tok_s: float) -> float:
    return tokens / tok_s / 3600 + RUN_OVERHEAD_H


def plan_session(jobs: list[Job], *, gpus: int = GPUS, tok_s: float, max_hours: float,
                 extra_h: float = 0.0) -> list[list[Job]]:
    """The jobs of each GPU, in launch order: each job goes to the GPU with the least work so far. ``extra_h`` is added
    to each job's estimate (its curve points). Raises ``ValueError`` if a GPU would be busy for more than
    ``max_hours``."""
    plan: list[list[Job]] = [[] for _ in range(gpus)]
    hours = [0.0] * gpus
    for job in jobs:
        if (alone := estimate_hours(job.tokens, tok_s) + extra_h) > max_hours + 1e-9:
            raise ValueError(f"{_label(job.arm, job.seed, job.replica)} alone takes {alone:.2f} h at {tok_s:g} tok/s, "
                             f"over max_hours {max_hours:g}")
        gpu = hours.index(min(hours))
        plan[gpu].append(job)
        hours[gpu] += estimate_hours(job.tokens, tok_s) + extra_h
    for gpu, busy in enumerate(hours):
        if busy > max_hours + 1e-9:
            raise ValueError(f"GPU {gpu} would be busy for {busy:.2f} h ({len(plan[gpu])} jobs at {tok_s:g} tok/s), "
                             f"over max_hours {max_hours:g}")
    return plan


def split_sessions(jobs: list[Job], *, gpus: int = GPUS, tok_s: float, max_hours: float,
                   extra_h: float = 0.0) -> list[list[list[Job]]]:
    """``jobs`` in order, cut into as few sessions as ``plan_session`` accepts one after another."""
    fits = {"gpus": gpus, "tok_s": tok_s, "max_hours": max_hours, "extra_h": extra_h}
    sessions, current = [], []
    for job in jobs:
        try:
            plan_session([*current, job], **fits)
        except ValueError:
            if not current:
                raise
            sessions.append(current)
            current = []
            plan_session([job], **fits)
        current.append(job)
    if current:
        sessions.append(current)
    return [plan_session(part, **fits) for part in sessions]


# ---------------------------------------------------------------------------------------------------------- the inputs
@dataclass(frozen=True)
class Inputs:
    dataset: Path
    shards: Path
    tokenizer: Path
    pools: Path


def load_inputs(input_root: Path, *, pools: Path | None = None, tokenizer: Path | None = None) -> Inputs:
    """The dataset at or below ``input_root``. Without ``tokenizer.json`` beside the shards (``data/B0`` on the Mac)
    the proxy tokenizer on record is taken."""
    root = Path(input_root)
    if (root / "shards").is_dir():
        dataset = root
    else:
        found = sorted(path.parent for path in root.rglob("pools.json") if (path.parent / "shards").is_dir())
        if len(found) != 1:
            raise ValueError(f"{root}: expected one folder with pools.json and shards/, found {len(found)}")
        dataset = found[0]
    if tokenizer is None:
        tokenizer = dataset / "tokenizer.json"
        if not tokenizer.is_file():
            from bda.tokenizer.e4b import load_proxy_tokenizer  # its imports are needed for this only
            tokenizer, _ = load_proxy_tokenizer()
    return Inputs(dataset, dataset / "shards", Path(tokenizer), Path(pools or dataset / "pools.json"))


def _check_pack_list(split: str, expected: dict[str, str], found: list[ShardInfo]) -> None:
    here = {shard.stem.name: shard.manifest_sha256 for shard in found}
    problems = []
    if missing := sorted(expected.keys() - here.keys()):
        problems.append(f"missing {missing}")
    if extra := sorted(here.keys() - expected.keys()):
        problems.append(f"not expected {extra}")
    if changed := sorted(name for name in expected.keys() & here.keys() if expected[name] != here[name]):
        problems.append(f"changed {changed}")
    if problems:
        raise ValueError(f"the {split} shards are not those of pools.json: {'; '.join(problems)}")


def verify_inputs(inputs: Inputs, mix_paths: list) -> dict:
    """Check the tokenizer, assert the shard list of ``pools.json``, read every shard whole (``verify_shard``) and
    check that each mix finds its lanes and packs. Returns what was checked."""
    pools = _read_json(inputs.pools)
    tokenizer_sha256 = file_sha256(inputs.tokenizer)
    if tokenizer_sha256 != pools["setup"]["tokenizer_sha256"]:
        raise ValueError(f"{inputs.tokenizer.name}: the tokenizer is {tokenizer_sha256}, but the shards of "
                         f"pools.json were made with {pools['setup']['tokenizer_sha256']}")
    splits = {}
    for split in ("train", "eval"):
        found = discover_shards(inputs.shards, split, tokenizer_sha256)
        _check_pack_list(split, {s["name"]: s["manifest_sha256"] for s in pools["shards"] if s["split"] == split},
                         found)
        for shard in found:
            verify_shard(shard)
        if shard_set_sha256(found) != pools["shard_set_sha256"][split]:
            raise ValueError(f"the {split} shard set sha256 is not the one of pools.json")
        splits[split] = found
    packs = {shard.pack_id for shard in splits["train"]}
    lanes = {shard.lane for shard in splits["train"]}
    for path in mix_paths:
        mix = load_mix(path)
        wanted = {pack for weights in mix.packs.values() for pack, weight in weights.items() if weight > 0}
        if absent := sorted(wanted - packs) + sorted(lane for lane, w in mix.lanes.items() if w > 0 and lane not in lanes):
            raise ValueError(f"mix {mix.name}: there are no train shards for {absent}")
    return {"train_shards": len(splits["train"]), "eval_shards": len(splits["eval"]),
            "tokenizer_sha256": tokenizer_sha256}


# ---------------------------------------------------------------------------------------------------------- the driver
def curves_scored(run_dir: Path, model_sha256: str, curve_steps: tuple[int, ...], curve_docs: int) -> bool:
    """Whether ``run_dir`` holds the scores of every curve point, of the run whose final model is ``model_sha256``."""
    for step in curve_steps:
        path = eval_bpb.curve_dir(run_dir, step) / "eval.json"
        if not path.is_file():
            return False
        record = _read_json(path)
        if (record.get("run_model_sha256"), record.get("docs_per_slice")) != (model_sha256, curve_docs):
            return False
    return True


def job_state(run_dir: Path, curve_steps: tuple[int, ...] = (), curve_docs: int = CURVE_DOCS) -> str:
    """``done``, ``curve`` (scored, without its curve points), ``score`` (trained, not scored), ``resume`` (checkpoints,
    no manifest) or ``train``."""
    run_dir = Path(run_dir)
    manifest = run_dir / "run_manifest.json"
    if manifest.is_file():
        record = run_dir / "eval" / "eval.json"
        model_sha256 = _read_json(manifest)["model_sha256"]
        if record.is_file() and _read_json(record)["model_sha256"] == model_sha256:
            return "done" if curves_scored(run_dir, model_sha256, curve_steps, curve_docs) else "curve"
        return "score"
    return "resume" if train.find_checkpoints(run_dir) else "train"


def prune_scored_run(run_dir: Path, curve_steps: tuple[int, ...], curve_docs: int = CURVE_DOCS) -> list[str]:
    """Delete the ``ckpt_*.pt`` of a run that has its manifest, the scores of its model and every curve point, and
    return their names. Any other run, and every run when there are no ``curve_steps``, keeps all of them."""
    if not curve_steps or job_state(run_dir, curve_steps, curve_docs) != "done":
        return []
    found = train.find_checkpoints(run_dir)
    for path in found.values():
        path.unlink()
    return [found[step].name for step in sorted(found)]


def _check_job(run_dir: Path, job: Job, tokenizer_sha256: str) -> None:
    """A finished run that would be skipped or scored must be the run the job asks for."""
    manifest = _read_json(run_dir / "run_manifest.json")
    step = manifest.get("step_tokens", train.STEP_TOKENS)
    wanted = {"seed": job.seed, "replica": job.replica, "total_tokens": job.tokens // step * step,
              "weights_sha256": file_sha256(job.mix), "tokenizer_sha256": tokenizer_sha256}
    if differ := {key: (manifest.get(key), value) for key, value in wanted.items() if manifest.get(key) != value}:
        raise ValueError(f"{run_dir}: holds a finished run of another job (found, wanted): {differ}")


def _progress(run_dir: Path, curve_steps: tuple[int, ...], curve_docs: int) -> tuple[int, int]:
    """How far the run in ``run_dir`` got: done, without its curve points, trained but not scored, its newest
    checkpoint, or nothing."""
    state = job_state(run_dir, curve_steps, curve_docs)
    if state == "resume":
        return 1, max(train.find_checkpoints(run_dir))
    return {"done": 4, "curve": 3, "score": 2, "train": 0}[state], 0


def _earlier_run(input_root: Path, job: Job, curve_steps: tuple[int, ...], curve_docs: int) -> Path | None:
    """The furthest of the run folders of ``job`` under ``input_root``; None if none has got anywhere."""
    found = sorted(path for path in Path(input_root).rglob(f"runs/{job.arm}/{job.folder}") if path.is_dir())
    progress = {path: _progress(path, curve_steps, curve_docs) for path in found}
    return max((path for path in found if progress[path] > (0, 0)), key=progress.get, default=None)


def _copy_run(source: Path, target: Path) -> None:
    """A writable copy: the files of an attached output are read-only. The files that say the run is trained and
    scored come last, so a copy that was cut short does not say so."""
    files = sorted((path for path in source.rglob("*") if path.is_file()),
                   key=lambda path: (path.name in ("run_manifest.json", "eval.json"), path))
    for path in files:
        out = target / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)


def _curve_command(run_dir: Path, inputs: Inputs, device: str, curve_steps: tuple[int, ...],
                   curve_docs: int) -> list[str]:
    return [sys.executable, "-m", "bda.proxy.eval_bpb", "--run", str(run_dir), "--eval-shards", str(inputs.shards),
            "--device", device, "--curve-steps", ",".join(map(str, curve_steps)), "--curve-docs", str(curve_docs)]


def _commands(job: Job, action: str, run_dir: Path, inputs: Inputs, device: str, model_args: dict,
              curve_steps: tuple[int, ...] = (), curve_docs: int = CURVE_DOCS) -> list[list[str]]:
    score = [sys.executable, "-m", "bda.proxy.eval_bpb", "--run", str(run_dir), "--eval-shards", str(inputs.shards),
             "--device", device]
    curve = [_curve_command(run_dir, inputs, device, curve_steps, curve_docs)] if curve_steps else []
    if action == "curve":
        return curve
    if action == "score":
        return [score, *curve]
    fit = [sys.executable, "-m", "bda.proxy.train", "--mix", job.mix, "--shards", str(inputs.shards),
           "--eval-shards", str(inputs.shards), "--seed", str(job.seed), "--tokens", str(job.tokens),
           "--device", device, "--out", str(run_dir), "--tokenizer", str(inputs.tokenizer)]
    if job.replica:
        fit += ["--replica", job.replica]
    for name, value in model_args.items():
        fit += [f"--{name.replace('_', '-')}", str(value)]
    if action == "resume":
        fit.append("--resume")
    return [fit, score, *curve]


def _start(argv: list[str], env: dict, log: Path) -> subprocess.Popen:
    with log.open("ab") as file:
        return subprocess.Popen(argv, env=env, stdout=file, stderr=subprocess.STDOUT)


def _tail(log: Path, lines: int) -> str:
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]) if log.is_file() else ""


def _gpu_env(gpu: int) -> dict:
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}


def _name(entry: dict) -> str:
    return _label(entry["arm"], entry["seed"], entry["replica"])


def _refusal(job: Job, inputs: Inputs) -> str | None:
    """Why ``job`` may not train: a pack its mix would wrap; None if it may."""
    report = capacity_report(Path(job.mix), inputs.pools, tokens=job.tokens)
    try:
        refuse_wrapping(report)
    except ValueError as error:
        return str(error)
    return None


def _check_curve_steps(job: Job, found: Path, curve_steps: tuple[int, ...]) -> None:
    """Raise ``ValueError`` unless the run ``job`` still has to train will keep a checkpoint of every curve step: one of
    those ``train.py`` names, or, in a run too short to rotate any out, one ``found`` already holds."""
    schedule = train.schedule_for(job.tokens)
    kept = set(schedule["checkpoint_steps"])
    if schedule["total_steps"] <= SAVE_EVERY:  # no periodic save: what the run holds stays
        kept |= set(train.find_checkpoints(found))
    if missing := [step for step in curve_steps if step not in kept]:
        named = ", ".join(map(str, schedule["checkpoint_steps"])) or "none"
        raise ValueError(f"{_label(job.arm, job.seed, job.replica)}: --curve-steps {missing} are not checkpoints this "
                         f"run keeps (a run of {job.tokens:,} tokens names: {named})")


def _entry(job: Job, work: Path, input_root: Path, inputs: Inputs, *, tok_s: float, device: str, model_args: dict,
           tokenizer_sha256: str, dry_run: bool, curve_steps: tuple[int, ...], curve_docs: int) -> dict:
    """What has to be done for ``job``, after copying its earlier run, if there is one, into ``work``."""
    run_dir = work / "runs" / job.arm / job.folder
    found, source = run_dir, None
    if job_state(run_dir) == "train" and (earlier := _earlier_run(input_root, job, curve_steps, curve_docs)):
        found = source = earlier
    action = job_state(found, curve_steps, curve_docs)
    if action in ("done", "curve", "score"):
        _check_job(found, job, tokenizer_sha256)
    reason = _refusal(job, inputs) if action in ("train", "resume") else None
    if action in ("train", "resume") and not reason:
        _check_curve_steps(job, found, curve_steps)
    done_tokens = max(train.find_checkpoints(found), default=0) * train.STEP_TOKENS if action == "resume" else 0
    if source is not None and not dry_run:
        _copy_run(source, run_dir)
    points = len(curve_steps) * CURVE_H
    if reason:
        hours = 0.0
    elif action in ("done", "curve", "score"):
        hours = {"done": 0.0, "curve": points, "score": RUN_OVERHEAD_H + points}[action]
    else:
        hours = estimate_hours(max(0, job.tokens - done_tokens), tok_s) + points
    status = "refused" if reason else "skipped" if action == "done" else "planned"
    commands = [] if status != "planned" else _commands(job, action, run_dir, inputs, device, model_args,
                                                        curve_steps, curve_docs)
    return {**asdict(job), "action": "skip" if action == "done" else action, "status": status, "gpu": None,
            "hours_estimated": round(hours, 3), "hours": None, "out": str(run_dir),
            "from": None if source is None else str(source),
            "log": str(work / "logs" / f"{job.arm}-{job.folder}.log"), "commands": commands,
            **({"reason": reason} if reason else {})}


def _baseline_runs(root: Path) -> list[tuple[Path, dict]]:
    """``(folder, manifest)`` of each finished B0 run under ``root``, by seed; replicas are not seeds of the study."""
    found: dict[int, tuple[Path, dict]] = {}
    for path in sorted(Path(root).rglob("run_manifest.json")):
        manifest = _read_json(path)
        if manifest.get("arm") != BASELINE_ARM or manifest.get("replica"):
            continue
        if (seed := manifest["seed"]) in found:
            raise ValueError(f"two {BASELINE_ARM} runs of seed {seed} under {root}: {found[seed][0]} and {path.parent}")
        found[seed] = (path.parent, manifest)
    if not found:
        raise ValueError(f"no finished {BASELINE_ARM} run (run_manifest.json) under {root}")
    return [found[seed] for seed in sorted(found)]


def _earlier_points(input_root: Path, seed: int, model_sha256: str, curve_steps: tuple[int, ...],
                    curve_docs: int) -> Path | None:
    """A folder under ``input_root`` that holds every curve point of the B0 run of ``seed``; None if there is none."""
    found = sorted(Path(input_root).rglob(f"runs/{BASELINE_ARM}/s{seed}"))
    return next((path for path in found if curves_scored(path, model_sha256, curve_steps, curve_docs)), None)


def _baseline_entries(root: Path, work: Path, inputs: Inputs, *, input_root: Path, device: str, tokenizer_sha256: str,
                      curve_steps: tuple[int, ...], curve_docs: int, dry_run: bool) -> list[dict]:
    """One job for each B0 run under ``root``: its curve points, written into ``work``. Points ``work`` or an earlier
    output under ``input_root`` already has are not scored again (the earlier ones are copied into ``work``).
    Everything the scoring would stop at is checked here, before any job starts."""
    eval_set = _read_json(inputs.pools)["shard_set_sha256"]["eval"]
    entries = []
    for source, manifest in _baseline_runs(root):
        seed = manifest["seed"]
        if manifest["tokenizer_sha256"] != tokenizer_sha256 or manifest["eval_shard_set_sha256"] != eval_set:
            raise ValueError(f"{source}: its tokenizer or eval shard set is not this dataset's")
        if missing := [f"ckpt_{step}.pt" for step in curve_steps if not (source / f"ckpt_{step}.pt").is_file()]:
            raise ValueError(f"{source}: has no {', '.join(missing)}, so its curve points cannot be scored")
        out = work / "runs" / BASELINE_ARM / f"s{seed}"
        done = curves_scored(out, manifest["model_sha256"], curve_steps, curve_docs)
        earlier = None if done else _earlier_points(input_root, seed, manifest["model_sha256"], curve_steps,
                                                    curve_docs)
        if earlier is not None:
            done = True
            if not dry_run:
                _copy_run(earlier / "eval_curve", out / "eval_curve")
        command = [*_curve_command(source, inputs, device, curve_steps, curve_docs), "--out", str(out / "eval_curve")]
        entries.append({
            "arm": BASELINE_ARM, "mix": None, "seed": seed, "tokens": 0, "replica": None,
            "action": "skip" if done else "curve", "status": "skipped" if done else "planned", "gpu": None,
            "hours_estimated": 0.0 if done else round(len(curve_steps) * CURVE_H, 3), "hours": None, "out": str(out),
            "from": str(earlier or source), "log": str(work / "logs" / f"{BASELINE_ARM}-s{seed}-curve.log"),
            "commands": [] if done else [command], "baseline_model_sha256": manifest["model_sha256"]})
    return entries


def run_session(jobs: list[Job], *, input_root: Path, work: Path, tok_s: float, max_hours: float,
                dry_run: bool = False, device: str = "cuda", gpus: int | None = None, model_args: dict | None = None,
                pools: Path | None = None, tokenizer: Path | None = None, poll_s: float = 30.0,
                curve_steps: tuple[int, ...] = (), curve_docs: int = CURVE_DOCS, prune_after_score: bool = False,
                score_checkpoints: Path | None = None) -> dict:
    """Run ``jobs``, one process per GPU (``CUDA_VISIBLE_DEVICES``), scoring each run after its training, then its
    checkpoints of ``curve_steps``; then the curve points of the B0 runs under ``score_checkpoints``. Writes and returns
    ``<work>/session_report.json``; a dry run checks the inputs and returns the plan, and writes nothing.
    ``model_args`` (``n_layer``, ...) changes the model size, for tests and for other studies."""
    model_args = dict(model_args or {})
    if unknown := sorted(set(model_args) - set(MODEL_ARGS)):
        raise ValueError(f"model_args {unknown} are not of {MODEL_ARGS}")
    curve_steps = tuple(curve_steps)
    if (prune_after_score or score_checkpoints) and not curve_steps:
        raise ValueError("--prune-after-score and --score-checkpoints need --curve-steps: checkpoints are scored "
                         "at those steps, and go only once their curve points are there")
    start = _now()
    work = Path(work).expanduser().absolute()  # a symlinked data/ keeps its name
    if gpus is None:
        gpus = (torch.cuda.device_count() if device == "cuda" else 0) or GPUS
    inputs = load_inputs(input_root, pools=pools, tokenizer=tokenizer)
    if twice := sorted({_label(j.arm, j.seed, j.replica) for j in jobs
                        if sum((o.arm, o.folder) == (j.arm, j.folder) for o in jobs) > 1}):
        raise ValueError(f"jobs listed twice, which would write one folder: {twice} (a repeat needs a tag)")
    checked = verify_inputs(inputs, sorted({job.mix for job in jobs}))
    baseline = [] if score_checkpoints is None else _baseline_entries(
        score_checkpoints, work, inputs, input_root=input_root, device=device,
        tokenizer_sha256=checked["tokenizer_sha256"], curve_steps=curve_steps, curve_docs=curve_docs, dry_run=dry_run)
    if both := sorted({_label(j.arm, j.seed, j.replica) for j in jobs for e in baseline
                       if (j.arm, j.folder) == (e["arm"], f"s{e['seed']}")}):
        raise ValueError(f"a job and --score-checkpoints would write one folder: {both}")
    entries = [_entry(job, work, input_root, inputs, tok_s=tok_s, device=device, model_args=model_args,
                      tokenizer_sha256=checked["tokenizer_sha256"], dry_run=dry_run, curve_steps=curve_steps,
                      curve_docs=curve_docs) for job in jobs]
    entries += baseline  # after the training jobs: one that does not fit any more loses nothing
    report = {"device": device, "gpus": gpus, "tok_s": tok_s, "max_hours": max_hours, "dry_run": dry_run,
              "curve_steps": list(curve_steps), "curve_docs": curve_docs, "checked": checked, "jobs": entries}

    def elapsed_h() -> float:
        return (_now() - start) / 3600

    def save() -> None:
        report["elapsed_h"] = round(elapsed_h(), 3)
        states = {e["status"] for e in entries}
        nothing_ran = "deferred" in states and not states - {"deferred"}
        report["ok"] = not states & {"failed", "stopped", "refused"} and not nothing_ran
        if not dry_run:
            _write_json(work / "session_report.json", report)

    def finished(entry: dict) -> bool:
        out = Path(entry["out"])
        if "baseline_model_sha256" in entry:
            return curves_scored(out, entry["baseline_model_sha256"], curve_steps, curve_docs)
        return job_state(out, curve_steps, curve_docs) == "done"

    def tidy(entry: dict) -> None:
        if not prune_after_score or "baseline_model_sha256" in entry:
            return
        if gone := prune_scored_run(Path(entry["out"]), curve_steps, curve_docs):
            print(f"{_name(entry)}: deleted {', '.join(gone)}", flush=True)

    save()
    if dry_run:
        return report
    for entry in entries:
        if entry["status"] == "skipped":
            tidy(entry)

    queue = [entry for entry in entries if entry["status"] == "planned"]
    running: dict[int, dict] = {}  # gpu -> {entry, process, commands left, start}

    def launch(gpu: int, run: dict) -> None:
        run["process"] = _start(run["commands"].pop(0), _gpu_env(gpu), Path(run["entry"]["log"]))

    def close(gpu: int, status: str) -> None:
        run = running.pop(gpu)
        entry = run["entry"]
        entry.update(status=status, hours=round((_now() - run["start"]) / 3600, 3))
        if status == "done":
            tidy(entry)
        print(f"[GPU {gpu}] {_name(entry)}: {status} after {entry['hours']} h\n"
              f"{_tail(Path(entry['log']), 5 if status == 'done' else 30)}", flush=True)
        save()

    heartbeat = _now()
    try:
        while queue or running:
            for gpu in range(gpus):
                while gpu not in running and queue:
                    entry = queue.pop(0)
                    if elapsed_h() + entry["hours_estimated"] > max_hours:
                        entry["status"] = "deferred"
                        print(f"{_name(entry)}: deferred, {entry['hours_estimated']} h do not fit "
                              f"in the {max_hours - elapsed_h():.2f} h left", flush=True)
                        save()
                        continue
                    Path(entry["out"]).mkdir(parents=True, exist_ok=True)
                    Path(entry["log"]).parent.mkdir(parents=True, exist_ok=True)
                    entry.update(status="running", gpu=gpu)
                    running[gpu] = {"entry": entry, "commands": list(entry["commands"]), "start": _now()}
                    print(f"[GPU {gpu}] {_name(entry)}: {entry['action']}", flush=True)
                    launch(gpu, running[gpu])
                    save()
            for gpu, run in list(running.items()):
                code = run["process"].poll()
                if code is None:
                    continue
                if code != 0:
                    close(gpu, "failed")
                elif run["commands"]:
                    launch(gpu, run)
                else:
                    close(gpu, "done" if finished(run["entry"]) else "failed")
            if running and elapsed_h() >= max_hours:
                for gpu, run in list(running.items()):
                    run["process"].kill()
                    run["process"].wait()
                    close(gpu, "stopped")
                for entry in queue:
                    entry["status"] = "deferred"
                queue.clear()
            if running:
                if _now() - heartbeat >= HEARTBEAT_S:
                    heartbeat = _now()
                    for gpu, run in running.items():
                        print(f"[GPU {gpu}] {elapsed_h():.2f} h: {_tail(Path(run['entry']['log']), 1)}", flush=True)
                _sleep(poll_s)
    finally:
        for run in running.values():  # the driver itself failed or was interrupted
            run["process"].kill()
    save()
    return report


# ----------------------------------------------------------------------------------------------------------- the probe
def segment_mask_check(cfg: ModelConfig, device: str, seg_lens=(300, 400, 324), seed: int = 0) -> dict:
    """A packed row under the segment mask must give the logits of each segment alone: exactly in fp32, and within the
    fp16 noise floor under fp16 autocast (``model.segment_mask_selftest`` does the same for bf16 only)."""
    torch.manual_seed(seed)
    model = ProxyLM(cfg).to(device).eval()
    generator = torch.Generator().manual_seed(seed)
    total = sum(seg_lens)
    x, y = (torch.randint(0, cfg.vocab_size, (1, total), generator=generator).to(device) for _ in range(2))
    seg = torch.repeat_interleave(torch.arange(len(seg_lens)), torch.tensor(seg_lens))[None].to(device)
    ends = torch.tensor(seg_lens).cumsum(0).tolist()

    def logits(fp16: bool):
        with train.autocast_for(device, "fp16" if fp16 else "fp32"):
            packed = model.logits(x, seg)[0]
            alone = torch.cat([model.logits(x[:, a:b])[0] for a, b in zip([0, *ends], ends, strict=False)])
        return packed.float(), alone.float()

    (packed32, alone32), (packed16, alone16) = logits(False), logits(True)
    scale = float(alone32.abs().max())
    diff32 = float((packed32 - alone32).abs().max())
    diff16 = float((packed16 - alone16).abs().max())
    floor = max(float((packed16 - alone32).abs().max()), float((alone16 - alone32).abs().max()))
    tolerance = 4 * max(floor, 1e-3 * scale)
    finite = bool(torch.isfinite(packed16).all() and torch.isfinite(alone16).all())
    return {"seg_lens": list(seg_lens), "logit_scale_max_abs": scale, "fp32_max_abs_logit_diff": diff32,
            "fp16_max_abs_logit_diff": diff16, "fp16_noise_floor_vs_fp32": floor, "fp16_tolerance": tolerance,
            "fp16_finite": finite, "fp16_loss_diff": abs(float(F.cross_entropy(packed16, y[0]))
                                                         - float(F.cross_entropy(alone16, y[0]))),
            "sdpa": sdpa_backend(device, torch.float16),
            "pass": bool(finite and diff32 <= 1e-3 * max(scale, 1.0) and diff16 <= tolerance)}


def newton_schulz_compare(model, batch, device: str, precision: str, scale: float) -> dict:
    """Muon's Newton-Schulz iteration in bf16 and in fp32 on the gradient of every 2D matrix for one batch."""
    muon, _ = train.build_optimizers(model)
    group = muon.param_groups[0]
    x, y, seg = (torch.from_numpy(a).to(device) for a in (batch.inputs, batch.targets, batch.seg))
    model.train()
    model.zero_grad(set_to_none=True)
    with train.autocast_for(device, precision):
        nll, _ = model.loss_sum(x, y, seg)
    (nll / y.numel() * scale).backward()
    names = {id(p): name for name, p in model.named_parameters()}
    cosines, differences, seconds = {}, {}, {"bf16": 0.0, "fp32": 0.0}
    for p in group["params"]:
        gradient = p.grad / scale
        if not torch.isfinite(gradient).all():
            raise RuntimeError(f"the gradient of {names[id(p)]} is not finite")
        out = {}
        for key, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            train.sync(device)
            t0 = time.perf_counter()
            out[key] = _orthogonalize(gradient, group["ns_coefficients"], group["ns_steps"], group["eps"], dtype)
            train.sync(device)
            seconds[key] += time.perf_counter() - t0
        a, b = out["bf16"].float(), out["fp32"].float()
        cosines[names[id(p)]] = float((a * b).sum() / (a.norm() * b.norm()))
        differences[names[id(p)]] = float((a - b).norm() / b.norm())
    model.zero_grad(set_to_none=True)
    worst = min(cosines, key=cosines.get)
    return {"matrices": len(cosines), "min_cosine": cosines[worst], "worst_matrix": worst,
            "max_relative_difference": max(differences.values()), "seconds_bf16": seconds["bf16"],
            "seconds_fp32": seconds["fp32"]}


def _metrics(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def _training_record(out: Path, step: int, resumed_at: int | None = None) -> dict:
    """What the probe's real ``train.py`` steps up to ``step`` measured, from their log and checkpoint."""
    rows = _metrics(out)
    parts = [rows] if resumed_at is None else [rows[:resumed_at], rows[resumed_at:]]
    # the first steps of a process warm up, as in the manifest's mean
    steady = [row for part in parts for row in part[min(20, len(part) // 2):]]
    k = max(1, min(10, len(rows) // 2))
    first, last = (statistics.fmean(r["loss"] for r in part) for part in (rows[:k], rows[-k:]))
    ckpt = torch.load(out / f"ckpt_{step}.pt", map_location="cpu", weights_only=True)
    tensors = [*ckpt["model"].values(), *(v for name in ("muon", "adamw") for state in ckpt[name]["state"].values()
                                          for v in state.values() if torch.is_tensor(v))]
    trace, previous = [], None
    for row in rows:
        if row["scaler_scale"] != previous:
            trace.append([row["step"], row["scaler_scale"]])
            previous = row["scaler_scale"]
    step_tokens = ckpt["rows"] * ckpt["seq_len"]
    return {"steps": len(rows), "step_tokens": step_tokens, "precision": ckpt["precision"],
            "ns_dtype": ckpt["ns_dtype"],
            "tok_s": step_tokens * len(steady) / sum(r["wall_step_s"] for r in steady),
            "step_s_median": statistics.median(r["step_s"] for r in steady),
            "optimizer_share": statistics.fmean(r["optimizer_share"] for r in steady),
            "peak_mem_gb": max(r["peak_mem_gb"] for r in rows), "loss_first": first, "loss_last": last,
            "loss_fell": last < first, "skipped_steps": sum(r["skipped"] for r in rows),
            "skipped_at": [r["step"] for r in rows if r["skipped"]], "scale_trace": trace,
            "finite_weights": all(bool(torch.isfinite(t).all()) for t in tensors)}


def probe_worker(*, input_root: Path, mix: Path, out: Path, device: str, pools: Path | None = None,
                 tokenizer: Path | None = None, model_args: dict | None = None, stop_after: int = PROBE_STEPS,
                 total_tokens: int = TOKENS, rows: int = train.ROWS, seq_len: int = train.SEQ_LEN,
                 bench_steps: int = BENCH_STEPS) -> dict:
    """Every check of the probe on one GPU. A check that fails is recorded under ``errors`` and the others still run;
    ``report.json`` is written after each. The real steps stop halfway and are resumed, as a session that goes on from
    an earlier one would be. ``newton_schulz`` (bf16 against fp32) is for information: the runs use fp32 where bf16 is
    emulated, so its failure does not make the report not ok."""
    model_args = dict(model_args or {})
    inputs = load_inputs(input_root, pools=pools, tokenizer=tokenizer)
    tokenizer_sha256, vocab, eos = train._load_tokenizer(str(inputs.tokenizer))
    cfg = ModelConfig(vocab_size=vocab, **model_args)
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"device_name": torch.cuda.get_device_name() if device == "cuda" else device,
              "torch": str(torch.__version__), "errors": {}, "ok": False, "complete": False}
    half = stop_after // 2
    shutil.rmtree(out / "train", ignore_errors=True)  # this worker's own scratch run

    def check(name: str, function) -> None:
        t0 = time.time()
        try:
            report[name] = function()
            report[name]["check_seconds"] = round(time.time() - t0, 1)
        except (Exception, SystemExit) as error:  # noqa: BLE001 - the probe reports what fails, a dtype or kernel too
            report["errors"][name] = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        print(f"{name}: {json.dumps(report.get(name, report['errors'].get(name)))}", flush=True)
        _write_json(out / "report.json", report)
        if device == "cuda":
            torch.cuda.empty_cache()

    def steps(stop: int, *extra: str) -> None:
        argv = ["--mix", str(mix), "--shards", str(inputs.shards), "--seed", "1234", "--tokens", str(total_tokens),
                "--rows", str(rows), "--seq-len", str(seq_len), "--device", device, "--out", str(out / "train"),
                "--tokenizer", str(inputs.tokenizer), "--stop-after", str(stop), "--save-every", str(stop_after)]
        for name, value in model_args.items():
            argv += [f"--{name.replace('_', '-')}", str(value)]
        train.main([*argv, *extra])

    def first_half() -> dict:
        steps(half)
        return _training_record(out / "train", half)

    def resume() -> dict:
        steps(stop_after, "--resume")
        report["train"].update(_training_record(out / "train", stop_after, resumed_at=half))
        log = _metrics(out / "train")
        ckpt = torch.load(out / "train" / f"ckpt_{stop_after}.pt", map_location="cpu", weights_only=True)
        return {"stopped_at": half, "resumed_to": stop_after, "loss_before": log[half - 1]["loss"],
                "loss_after": log[half]["loss"], "resume_mismatches": ckpt["resume_mismatches"]}

    def trained_model() -> tuple[ProxyLM, str, float]:
        """The model after the real steps, or the untrained one if they failed."""
        torch.manual_seed(1234)
        model = ProxyLM(cfg)
        precision, scale = train.resolve_precision(device, "auto"), 1.0
        if found := train.find_checkpoints(out / "train"):
            ckpt = torch.load(found[max(found)], map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model"])
            scale = ckpt["scaler"]["scale"] if ckpt["scaler"] else 1.0
        return model.to(device), precision, scale

    def newton_schulz() -> dict:
        model, precision, scale = trained_model()
        shards = discover_shards(inputs.shards, "train", tokenizer_sha256)
        batch = MixtureSampler(shards, load_mix(mix), seed=1234, rows=rows, seq_len=seq_len, bos_id=eos,
                               eos_id=eos).next_batch()
        return newton_schulz_compare(model, batch, device, precision, scale)

    def score() -> dict:
        model, precision, _ = trained_model()
        shards = eval_bpb.eval_shards(inputs.shards, tokenizer_sha256)
        t0 = time.time()
        docs = eval_bpb.score_slices(model, shards, seq_len=seq_len, bos_id=eos, device=device, precision=precision,
                                     out_dir=out / "eval",
                                     step=max(train.find_checkpoints(out / "train"), default=0))
        seconds = time.time() - t0
        return {"slices": len(shards), "docs": len(docs), "tokens": int(docs["tokens"].sum()), "seconds": seconds,
                "scored_tok_s": int(docs["tokens"].sum()) / seconds}

    def bench() -> dict:
        return measure_throughput(cfg, device, rows=rows, seq_len=seq_len, steps=bench_steps, autocast="none")

    # the real steps first: their peak memory is then their own
    for name, function in (("train", first_half), ("resume", resume), ("newton_schulz", newton_schulz),
                           ("eval", score),
                           ("segment_mask", lambda: segment_mask_check(
                               ModelConfig(vocab_size=vocab, init_std=0.04, **model_args), device)),
                           ("bench", bench)):
        check(name, function)
    for path in train.find_checkpoints(out / "train").values():
        path.unlink()  # nothing reads them again
    report["ok"] = (not report["errors"].keys() - {"newton_schulz"} and report["segment_mask"]["pass"]
                    and report["train"]["finite_weights"] and report["train"]["loss_fell"])
    report["complete"] = True
    _write_json(out / "report.json", report)
    return report


def probe(*, input_root: Path, mix: Path, work: Path, max_hours: float, device: str = "cuda", gpus: int | None = None,
          pools: Path | None = None, tokenizer: Path | None = None, **options) -> dict:
    """The E0 probe: ``probe_worker`` on every GPU at once. Writes and returns ``<work>/kaggle_t4.json``; the rate
    that sizes the next batch is that of the slowest GPU's real training steps (``tok_s_for_batch_2``)."""
    work = Path(work).expanduser().absolute()  # a symlinked data/ keeps its name
    if gpus is None:
        gpus = (torch.cuda.device_count() if device == "cuda" else 0) or GPUS
    inputs = load_inputs(input_root, pools=pools, tokenizer=tokenizer)
    checked = verify_inputs(inputs, [mix])
    deadline = _now() + max_hours * 3600
    (work / "logs").mkdir(parents=True, exist_ok=True)
    runs = []
    for gpu in range(gpus):
        out = work / "probe" / f"gpu{gpu}"
        spec = {"input_root": str(input_root), "mix": str(mix), "out": str(out), "device": device,
                "pools": str(inputs.pools), "tokenizer": str(inputs.tokenizer), **options}
        _write_json(work / "probe" / f"gpu{gpu}.json", spec)
        (out / "report.json").unlink(missing_ok=True)
        argv = [sys.executable, "-m", "bda.proxy.kaggle", "--probe-worker", str(work / "probe" / f"gpu{gpu}.json")]
        log = work / "logs" / f"probe-gpu{gpu}.log"
        runs.append((out, log, _start(argv, _gpu_env(gpu), log)))
    reports = []
    for gpu, (out, log, process) in enumerate(runs):
        while process.poll() is None and _now() < deadline:
            _sleep(min(10.0, max_hours * 360))
        if process.poll() is None:
            process.kill()
            process.wait()
        print(f"--- GPU {gpu}\n{_tail(log, 15)}", flush=True)
        found = out / "report.json"
        record = _read_json(found) if found.is_file() else {"ok": False, "errors": {}}
        if not record.get("complete"):
            record["errors"]["worker"] = (f"stopped before the last check: exit code {process.returncode}\n"
                                          f"{_tail(log, 30)}")
        reports.append(record)
    rates = [r["train"]["tok_s"] for r in reports if "train" in r]
    rate = min(rates) if len(rates) == gpus else None
    notes = []
    if device == "cuda" and (gpus != GPUS or not all("T4" in r.get("device_name", "") for r in reports)):
        notes.append(f"expected {GPUS} T4s, got {[r.get('device_name') for r in reports]}")
    ok = not notes and all(r["ok"] for r in reports)
    notes += [f"GPU {gpu}: the bf16 against fp32 comparison failed (for information): {r['errors']['newton_schulz']}"
              for gpu, r in enumerate(reports) if "newton_schulz" in r["errors"]]
    if rate is not None and rate < CUT_TOK_S:
        notes.append(f"under {CUT_TOK_S} tok/s: apply the spec's cut order before any study")
    elif rate is not None and rate < WARN_TOK_S:
        notes.append(f"under {WARN_TOK_S} tok/s: propose cuts")
    report = {"setup": {"what": "E0 probe: real train.py steps of B0, Newton-Schulz, eval, segment mask, bench",
                        "device": device, "torch": str(torch.__version__), "commit": train.git_info()["commit"],
                        "date": datetime.now(UTC).date().isoformat(), "tag": "measured", **checked},
              "gpus": reports, "tok_s_for_batch_2": rate, "notes": notes, "ok": ok}
    _write_json(work / "kaggle_t4.json", report)
    return report


# --------------------------------------------------------------------------------------------- the dataset of batch 0
WIKIPEDIA_NOTICE = (
    "`eval/india_knowledge` holds text of English Wikipedia articles by Wikipedia contributors "
    "(https://en.wikipedia.org/), from the 20231101 dump as redistributed in wikimedia/wikipedia, revision b04c8d1c. "
    "It is licensed under Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, "
    "https://creativecommons.org/licenses/by-sa/4.0/); the original text is also offered under the GFDL. Changes: 500 "
    "articles chosen by a rule on their first paragraph, normalised to NFC and tokenized. Provided without "
    "warranties. If you share this text or an adaptation, keep this notice and use CC BY-SA 4.0 or a compatible "
    "licence.")


_CHANGES = "sampled documents, screened against the eval slices, normalised to NFC and tokenized"
# The arm sources whose text needs more than its row in the table: share-alike (by source id) and amber.
SHARE_ALIKE_NOTICES = {
    "wikipedia": (
        "holds text of the Indic-language Wikipedias by Wikipedia contributors (https://www.wikipedia.org/), "
        "redistributed in wikimedia/wikipedia. It is licensed under Creative Commons Attribution-ShareAlike 4.0 "
        "International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/); older revisions may be under "
        "CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/), and the text is also offered under the GFDL. "
        f"Changes: {_CHANGES}, near duplicates removed. Provided without warranties. If you share this text or an "
        "adaptation, keep this notice and use CC BY-SA 4.0 or a compatible licence."),
    "wikisource-indic": (
        "holds text of the Indic-language Wikisources by Wikisource contributors (https://wikisource.org/), "
        "redistributed in wikimedia/wikisource. It is licensed under Creative Commons Attribution-ShareAlike 4.0 "
        "International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/); older revisions may be under "
        "CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/), and the text is also offered under the GFDL. "
        f"Changes: {_CHANGES}. Provided without warranties. If you share this text or an adaptation, keep this notice "
        "and use CC BY-SA 4.0 or a compatible licence."),
}
AMBER_NOTICES = {
    "hplt-3": (
        "holds web pages of HPLT 3.0 (https://hplt-project.org/datasets/v3.0). Atlas status amber: CC0-1.0 covers "
        "the packaging only, HPLT does not own the text, and page copyright stays with the pages' authors. Keep it "
        "private and do not redistribute it."),
    "nemotron-indic-specialized": (
        "holds synthetic text of nvidia/Nemotron-Pretraining-Indic-Specialized-v1. Atlas status amber: mostly "
        "CC-BY-4.0 with share-alike parts (CC BY-SA and GFDL), which are not marked row by row, so treat all of it as "
        "share-alike (LicenseRef-mixed-cc-by-sa-gfdl). Keep it private and do not redistribute it."),
}


def _source_notices(pools: dict, notices: dict[str, str]) -> list[str]:
    """One line for each source of ``notices`` that has train shards, naming them."""
    lines = []
    for source, notice in notices.items():
        names = [f"`train/{shard['name']}`" for shard in pools["shards"]
                 if shard["split"] == "train" and any(s["source"] == source for s in shard["sources"])]
        if names:
            lines += [f"{', '.join(names)} {notice}", ""]
    return lines


def _notices(pools: dict, tokenizer_sha256: str, title: str) -> str:
    lines = [
        f"# Licences and notices: {title}", "",
        "This Kaggle dataset is **private**. It holds tokenized third-party text for the proxy experiments of",
        "https://github.com/daharalabs/bharat-data-atlas. Do not make it public and do not share it: each source",
        "keeps its own terms, below.", "",
        "## Tokenizer", "",
        f"`tokenizer.json` (sha256 `{tokenizer_sha256}`) is for **research use only**: the corpus it was trained on",
        "has Salesforce xLAM rows, which are released for research.", "",
        "## Shards", "", "| Split | Shard | Licence | Source | Use | Atlas status |", "|---|---|---|---|---|---|",
    ]
    for shard in pools["shards"]:
        sources = sorted({f"{s.get('hf_id') or s['source']}{' @ ' + s['revision'] if s.get('revision') else ''}"
                          for s in shard["sources"]})
        lines.append(f"| {shard['split']} | `{shard['name']}` | {shard['licence']} | {'; '.join(sources)} | "
                     f"{'research use only' if shard.get('research_only') else 'as licensed'} | "
                     f"{shard.get('status') or 'not in the atlas'} |")
    share_alike = _source_notices(pools, SHARE_ALIKE_NOTICES)
    if any(shard["name"] == "india_knowledge" for shard in pools["shards"]):
        share_alike = [WIKIPEDIA_NOTICE, "", *share_alike]
    if share_alike:
        lines += ["", "## Text under CC BY-SA", "", *share_alike[:-1]]
    if amber := _source_notices(pools, AMBER_NOTICES):
        lines += ["", "## Amber sources", "", *amber[:-1]]
    lines += ["", "## Code", "",
              "The `code` shards hold files of codeparrot/github-code-clean under their repositories' own licences,",
              "kept only where that is MIT, Apache-2.0, BSD, ISC, CC0 or Unlicense. Repository names are not stored in",
              "the shards.", ""]
    return "\n".join(lines)


def stage_dataset(out: Path, *, input_root: Path, metadata: Path, pools: Path | None = None,
                  tokenizer: Path | None = None) -> dict[str, int]:
    """Copy into ``out`` exactly what the private dataset of ``metadata`` holds: the shards of ``pools.json``, the
    tokenizer, ``pools.json``, the licence README (under the metadata's title) and ``dataset-metadata.json``: four files
    a shard and four more, or it raises. Returns each file's size in bytes. Uploads nothing."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    inputs = load_inputs(input_root, pools=pools, tokenizer=tokenizer)
    verify_inputs(inputs, [])
    record = _read_json(inputs.pools)
    for shard in discover_shards(inputs.shards, "train", file_sha256(inputs.tokenizer)) + discover_shards(
            inputs.shards, "eval", file_sha256(inputs.tokenizer)):
        for suffix in SHARD_SUFFIXES:
            source = shard.stem.with_name(shard.stem.name + suffix)
            target = out / "shards" / source.relative_to(inputs.shards)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    shutil.copyfile(inputs.tokenizer, out / "tokenizer.json")
    shutil.copyfile(inputs.pools, out / "pools.json")
    shutil.copyfile(metadata, out / "dataset-metadata.json")
    (out / "README.md").write_text(_notices(record, file_sha256(inputs.tokenizer), _read_json(metadata)["title"]),
                                   encoding="utf-8")
    files = {path.relative_to(out).as_posix(): path.stat().st_size for path in sorted(out.rglob("*")) if path.is_file()}
    # the shards, then tokenizer.json, pools.json, README.md and dataset-metadata.json
    if len(files) != (expected := len(record["shards"]) * len(SHARD_SUFFIXES) + 4):
        raise ValueError(f"{out} holds {len(files)} files, not the {expected} of {len(record['shards'])} shards")
    return files


# ----------------------------------------------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m bda.proxy.kaggle", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group()
    what.add_argument("--probe", action="store_true", help="the E0 probe")
    what.add_argument("--probe-worker", help="one GPU of the probe (started by --probe)")
    what.add_argument("--stage-dataset", help="folder to copy the private dataset's files into")
    p.add_argument("--dry-run", action="store_true", help="check the inputs and print the sessions; writes nothing")
    p.add_argument("--jobs", help="ARM:SEED[:TAG],... ; the mix is <experiments>/<ARM>/mix.yaml, or <mix-dir>/"
                                  "<ARM>.yaml; TAG marks a replica (the same seed again)")
    p.add_argument("--mix-dir", help="folder of the arms' mixes (E6); pools.json and the dataset's metadata default "
                                     "to <mix-dir>/../results/pools.json and <mix-dir>/../kaggle/")
    p.add_argument("--curve-steps", type=eval_bpb.steps_list,
                   help="checkpoints of each run to score on the first documents of each eval shard, e.g. 4272,5188")
    p.add_argument("--curve-docs", type=int, default=CURVE_DOCS,
                   help=f"with --curve-steps: documents of each eval shard (default {CURVE_DOCS})")
    p.add_argument("--prune-after-score", action="store_true",
                   help="delete a run's ckpt_*.pt once its scores and curve points are there")
    p.add_argument("--score-checkpoints", help="folder of finished B0 runs: score their --curve-steps checkpoints "
                                               "into --work")
    p.add_argument("--tokens", type=int, default=TOKENS, help="training tokens of each job")
    p.add_argument("--tok-s", type=float, help="training tokens a second of one GPU, from the probe")
    p.add_argument("--max-hours", type=float, help="hours of this session")
    p.add_argument("--input", help="folder of the dataset (and of earlier sessions' outputs)")
    p.add_argument("--work", default="data/runs/kaggle", help="folder of the runs (/kaggle/working)")
    p.add_argument("--experiments", default="experiments")
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    p.add_argument("--pools", help="pools.json (default: with --mix-dir the one beside it, else the arm's committed "
                                   "one, else the dataset's)")
    p.add_argument("--tokenizer")
    a = p.parse_args(argv)
    if a.probe_worker:
        return a
    if a.input is None:
        p.error("--input is needed")
    if a.probe and a.max_hours is None:
        p.error("--probe needs --max-hours")
    if not (a.probe or a.stage_dataset):
        if not (a.jobs or a.score_checkpoints) or a.tok_s is None or a.max_hours is None:
            p.error("a session needs --jobs, --tok-s and --max-hours")
        if (a.prune_after_score or a.score_checkpoints) and not a.curve_steps:
            p.error("--prune-after-score and --score-checkpoints need --curve-steps")
        if a.curve_docs < 1:
            p.error("--curve-docs is 1 or more")
    return a


def _shown(value: str) -> str:
    """A path as a printed command shows it: relative to the working folder when under it, so no home folder."""
    if value == sys.executable:
        return "python"
    path, here = Path(value), Path.cwd()
    return str(path.relative_to(here)) if path.is_absolute() and path.is_relative_to(here) else value


def _print_plan(report: dict, pools: Path) -> None:
    checked = report["checked"]
    print(f"verified {checked['train_shards']} train and {checked['eval_shards']} eval shards against "
          f"{_shown(str(pools.absolute()))}; tokenizer sha256 {checked['tokenizer_sha256']}")
    actions = {_name(e): e["action"] for e in report["jobs"]}
    for entry in report["jobs"]:
        if entry["status"] == "refused":
            print(f"REFUSED {_name(entry)}: {entry['reason']}")
        elif entry["action"] == "skip":
            print(f"skip {_name(entry)}: done")
    planned = [e for e in report["jobs"] if e["status"] == "planned"]
    pending = [Job(e["arm"], e["mix"], e["seed"], e["tokens"], e["replica"])
               for e in planned if "baseline_model_sha256" not in e]
    extra = len(report["curve_steps"]) * CURVE_H
    # planned on full runs: an upper bound for a run that only has to be resumed or scored
    sessions = split_sessions(pending, gpus=report["gpus"], tok_s=report["tok_s"], max_hours=report["max_hours"],
                              extra_h=extra)
    plans = [[[(f"{_label(job.arm, job.seed, job.replica)} ({actions[_label(job.arm, job.seed, job.replica)]})",
                estimate_hours(job.tokens, report["tok_s"]) + extra) for job in queue] for queue in plan]
             for plan in sessions]
    # the B0 curve points run after the training jobs, on whichever GPU is free first
    for entry in (e for e in planned if "baseline_model_sha256" in e):
        item = (f"{_name(entry)} (curve points)", entry["hours_estimated"])
        busy = [sum(hours for _, hours in queue) for queue in plans[-1]] if plans else []
        if not plans or min(busy) + item[1] > report["max_hours"]:
            plans.append([[] for _ in range(report["gpus"])])
            busy = [0.0] * report["gpus"]
        plans[-1][busy.index(min(busy))].append(item)
    for number, plan in enumerate(plans, start=1):
        print(f"session {number} of {len(plans)} ({report['tok_s']:g} tok/s a GPU, at most "
              f"{report['max_hours']:g} h):")
        for gpu, queue in enumerate(plan):
            listed = ", ".join(name for name, _ in queue)
            print(f"  GPU {gpu}: {listed or 'idle'}: {sum(hours for _, hours in queue):.2f} h [estimate]")
    for entry in report["jobs"]:
        for command in entry["commands"]:
            print("  $", " ".join(_shown(part) for part in command))


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.probe_worker:
        return 0 if probe_worker(**_read_json(a.probe_worker))["ok"] else 1
    experiments = Path(a.experiments)
    mix_dir = Path(a.mix_dir) if a.mix_dir else None
    jobs = []
    for item in (a.jobs or "").split(",") if a.jobs else []:
        try:
            arm, seed, *tag = item.split(":")
            if len(tag) > 1:
                raise ValueError("more than ARM:SEED:TAG")
            mix = experiments / arm / "mix.yaml" if mix_dir is None else mix_dir / f"{arm}.yaml"
            job = Job(arm, str(mix), int(seed), a.tokens, *tag)
        except ValueError as error:
            raise SystemExit(f"--jobs {item!r}: not ARM:SEED or ARM:SEED:TAG ({error})") from None
        if not mix.is_file():
            raise SystemExit(f"--jobs {item!r}: no mix file {mix} (an arm that is supply_limited has none)")
        if load_mix(job.mix).name != arm:
            raise SystemExit(f"{job.mix}: names {load_mix(job.mix).name!r}, not {arm!r}")
        jobs.append(job)
    pools = Path(a.pools) if a.pools else None
    if pools is None and mix_dir is not None and not a.probe:
        pools = mix_dir.parent / "results" / "pools.json"  # never the dataset's own
        if not pools.is_file():
            raise SystemExit(f"no {pools}: --mix-dir takes the committed pools.json beside it "
                             f"(experiments/E6/run_pools.sh writes it), or give --pools")
    elif pools is None:
        committed = experiments / (jobs[0].arm if jobs else "B0") / "results" / "pools.json"
        pools = committed if committed.is_file() else None
    tokenizer = Path(a.tokenizer) if a.tokenizer else None
    if a.stage_dataset:
        study = experiments / "B0" if mix_dir is None else mix_dir.parent
        files = stage_dataset(Path(a.stage_dataset), input_root=a.input, pools=pools, tokenizer=tokenizer,
                              metadata=study / "kaggle" / "dataset-metadata.json")
        for name, size in files.items():
            print(f"{size:>12,}  {name}")
        print(f"{sum(files.values()):>12,}  bytes in {len(files)} files under {a.stage_dataset}; nothing uploaded")
        return 0
    if a.probe:
        report = probe(input_root=a.input, mix=experiments / "B0" / "mix.yaml", work=a.work, max_hours=a.max_hours,
                       device=a.device, pools=pools, tokenizer=tokenizer)
        print(json.dumps(report, indent=1))
        print("PROBE OK" if report["ok"] else "PROBE FAILED", flush=True)
        return 0 if report["ok"] else 1
    report = run_session(jobs, input_root=a.input, work=a.work, tok_s=a.tok_s, max_hours=a.max_hours,
                         dry_run=a.dry_run, device=a.device, pools=pools, tokenizer=tokenizer,
                         curve_steps=a.curve_steps or (), curve_docs=a.curve_docs,
                         prune_after_score=a.prune_after_score,
                         score_checkpoints=Path(a.score_checkpoints) if a.score_checkpoints else None)
    if a.dry_run:
        _print_plan(report, pools or load_inputs(a.input, tokenizer=tokenizer).pools)
        return int(any(entry["status"] == "refused" for entry in report["jobs"]))
    for entry in report["jobs"]:
        print(f"{_name(entry)}: {entry['action']} -> {entry['status']}"
              + (f" ({entry['reason']})" if "reason" in entry else ""))
    line = "SESSION OK" if report["ok"] else "SESSION FAILED"
    if left := [_name(e) for e in report["jobs"] if e["status"] == "deferred"]:
        line += f", {len(left)} JOB(S) DEFERRED ({', '.join(left)})" + (": run another session" if report["ok"] else "")
    again = ""
    if left or not report["ok"]:
        again = "; push again only with this session's output attached, or its finished runs train again"
    print(f"{line} after {report['elapsed_h']} h{again}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

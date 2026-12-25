# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/train_proxy.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: torch Muon/AdamW; WSD from 85% and branching; fp16; checkpoints and resume; mix file and bda-shard-v1; no doc weights, eval or micro-rows.
"""Train one proxy run: a small dense LM on a data mix, from bda-shard-v1 train shards.

    python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards \\
        --seed 1234 --tokens 100000000 --device cuda --out data/runs/B0/s1234

**Steps.** One step is ``rows x seq_len`` tokens (16 x 1,024), ``--tokens`` rounded down to whole steps. The seed sets
the model's initialisation (drawn on the CPU, so it is the same on every device) and the data order.

**Pools** (``bda.proxy.capacity``). Before anything is written: a run that would draw more from a pack than
``max_epochs`` times what it holds, its parent's draws included, is refused (``max_epochs`` is a key of the mix, 1 unless
the run means to repeat data, and is recorded in the manifest). A pack under 1.1 x what is drawn from it, per epoch, is
warned about and recorded (``supply_warnings``).

**Optimizer and schedule.** Muon on every 2D matrix, the tied embedding included, and AdamW on the 0D and 1D
parameters (D6's grouping and rates). The Muon is torch's with its Newton-Schulz iteration in bf16 where the device
has bf16 of its own and in fp32 elsewhere (``bda.proxy.muon``). WSD: 5% linear warmup, stable to 85%, linear decay to 0.

**Checkpoints.** ``ckpt_<step>.pt`` every ``--save-every`` steps and at ``--stop-after``; the last two are kept, plus,
in a 100M-token run, the branch points: 70M tokens and the step where the decay starts (85%). A checkpoint holds the sampler's state after the last batch that
was TRAINED ON (the prefetcher's sampler runs ahead of it). ``--resume`` takes the newest checkpoint in ``--out``,
replays the sampler to it and ends with the weights the uninterrupted run would have had. Another torch or other code
than the checkpoint's is warned about and recorded in the manifest (``resume_mismatches``). A run that was resumed
from a checkpoint of uncommitted code stays ``dirty`` in its later checkpoints and in the manifest.

**Branch.** ``--branch-from <ckpt> --decay-start <step>`` takes the model, optimizers and scaler of a parent run and
trains ``--tokens`` more on ``--mix``: no warmup, decay from ``--decay-start``. Each pack goes on from the parent's
cursor; the tokens the parent had drawn but not trained on are dropped and counted. Every paired arm of a study,
the one that keeps the parent's mix too, goes through this path. A branch keeps the parent's ``resume_mismatches``,
adds those between the parent's checkpoint and this process, and records the parent's git state
(``branch_parent_git``); each is warned about, and so is a parent whose git state is dirty or was not recorded.

**fp16** (a T4 has no bf16 of its own) uses a GradScaler; a step whose gradients overflow moves neither optimizer. The
run stops after 10 such steps in a row, or when there are more than 5 and more than 1% of the steps (checked at every
step), and at once on a loss that is not finite. Every metrics row has the scale.

Writes to ``--out`` (outside the repository, or under its ``data/runs/``): metrics.jsonl, composition.jsonl,
ckpt_<step>.pt, model.pt and, last, run_manifest.json. A folder that has a manifest is a finished run.
"""
import argparse
import hashlib
import json
import math
import os
import queue
import re
import resource
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bda.proxy.capacity import SUPPLY_MARGIN, check_run
from bda.proxy.mixture import MixtureSampler, load_mix
from bda.proxy.model import ModelConfig, ProxyLM, autocast_ctx
from bda.proxy.muon import Muon
from bda.proxy.shards import EOS, discover_shards, shard_set_sha256, verify_shard

ROWS, SEQ_LEN = 16, 1024
STEP_TOKENS = ROWS * SEQ_LEN
OPTIM = {"muon_lr": 0.006, "adamw_lr": 0.001, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0,
         "momentum": 0.95, "nesterov": True, "ns_steps": 5, "warmup_frac": 0.05, "decay_start_frac": 0.85}
GRAD_CLIP = 1.0
MAX_SKIPPED_SHARE, SKIP_FLOOR, MAX_SKIPS_IN_A_ROW = 0.01, 5, 10
BRANCH_RUN_TOKENS = 100_000_000  # a run of this size keeps the checkpoint at this token count and at decay_start
BRANCH_TOKENS = 70_000_000
KEEP_ROLLING = 2
CKPT_FORMAT = "bda-proxy-ckpt-v1"
_HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------------------- optimizers and schedule
def build_optimizers(model, ns_dtype: torch.dtype = torch.float32) -> tuple[torch.optim.Muon, torch.optim.AdamW]:
    """Muon on every 2D parameter (its rate scaled by sqrt(max(1, rows / cols))), AdamW on the 0D and 1D ones."""
    parameters = list(model.parameters())
    if any(p.ndim > 2 for p in parameters):
        raise ValueError("Muon takes 2D matrices and AdamW 0D and 1D parameters; this model has more dimensions")
    muon = Muon([p for p in parameters if p.ndim == 2], ns_dtype=ns_dtype, lr=OPTIM["muon_lr"],
                momentum=OPTIM["momentum"], nesterov=OPTIM["nesterov"], ns_steps=OPTIM["ns_steps"],
                weight_decay=OPTIM["weight_decay"], adjust_lr_fn="original")
    adamw = torch.optim.AdamW([p for p in parameters if p.ndim < 2], lr=OPTIM["adamw_lr"], betas=OPTIM["betas"],
                              eps=OPTIM["eps"], weight_decay=OPTIM["weight_decay"])
    return muon, adamw


def lr_scale(step: int, *, total_steps: int, warmup_steps: int, decay_start: int) -> float:
    """WSD: the multiplier of both peak rates at 1-based ``step``. It reaches 0 at ``total_steps``."""
    if step <= warmup_steps:
        return step / warmup_steps
    if step <= decay_start:
        return 1.0
    return (total_steps - step) / (total_steps - decay_start)


def schedule_for(total_tokens: int, step_tokens: int = STEP_TOKENS) -> dict:
    total = total_tokens // step_tokens
    decay_start = round(OPTIM["decay_start_frac"] * total)
    named = sorted({round(BRANCH_TOKENS / step_tokens), decay_start}) if total_tokens == BRANCH_RUN_TOKENS else []
    return {"total_steps": total, "warmup_steps": max(1, round(OPTIM["warmup_frac"] * total)),
            "decay_start": decay_start, "checkpoint_steps": named}


# ------------------------------------------------------------------------------------------------- precision and fp16
def native_bf16(device: str) -> bool:
    """MPS, or a GPU that computes in bf16 itself. A T4 says it supports bf16 but only emulates it."""
    if device == "cuda":
        return torch.cuda.is_bf16_supported(including_emulation=False)
    return device == "mps"


def ns_dtype_for(device: str) -> torch.dtype:
    """The dtype of Muon's Newton-Schulz iteration on ``device``."""
    return torch.bfloat16 if native_bf16(device) else torch.float32


def resolve_precision(device: str, precision: str) -> str:
    """``auto``: bf16 on MPS and on a GPU with bf16 of its own, fp16 on an older GPU (T4), fp32 on the CPU."""
    if precision == "auto":
        if native_bf16(device):
            return "bf16"
        return "fp16" if device == "cuda" else "fp32"
    if precision == "fp16" and device != "cuda":
        raise SystemExit(f"--precision fp16 needs cuda, not {device}")
    return precision


def autocast_for(device: str, precision: str):
    """The autocast context of a resolved precision (``autocast_ctx`` of model.py has no fp16)."""
    if precision == "fp16":
        return torch.autocast(device_type=device, dtype=torch.float16)
    return autocast_ctx(device, "bf16" if precision == "bf16" else "none")


def check_scaler(skipped: int, steps: int, loss: float, consecutive: int = 0) -> None:
    """Stop a run that would otherwise train silently on skipped steps. A few skips are a GradScaler finding its
    scale."""
    if not math.isfinite(loss):
        raise RuntimeError(f"non-finite loss ({loss}): stopping the run")
    if consecutive >= MAX_SKIPS_IN_A_ROW:
        raise RuntimeError(f"the GradScaler skipped {consecutive} consecutive steps: the gradients overflow in fp16; "
                           f"stopping the run")
    if skipped > max(SKIP_FLOOR, MAX_SKIPPED_SHARE * steps):
        raise RuntimeError(f"the GradScaler skipped {skipped} of {steps} steps, more than {SKIP_FLOOR} and more than "
                           f"{MAX_SKIPPED_SHARE:.0%}: the gradients overflow in fp16; stopping the run")


def optimizer_step(model, optimizers, scaler=None) -> tuple[float, bool]:
    """Unscale, clip and step both optimizers, or neither: ``(gradient norm, whether the step was skipped)``."""
    if scaler is not None:
        for optimizer in optimizers:
            scaler.unscale_(optimizer)
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
    skipped = not math.isfinite(norm)
    if skipped and scaler is None:
        raise RuntimeError(f"non-finite gradient norm ({norm}): stopping the run")
    if not skipped:
        for optimizer in optimizers:
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
    if scaler is not None:
        scaler.update()  # lowers the scale after an overflow
    return norm, skipped


# ------------------------------------------------------------------------------------------------------------ devices
def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def mem_bytes(device):
    """Peak memory in bytes: exact on cuda; on mps the largest allocation seen at our sample points; cpu: max RSS."""
    if device == "cuda":
        return torch.cuda.max_memory_allocated()
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _platform(device: str) -> str:
    if device != "cuda":
        return "mac-mps" if device == "mps" else "cpu"
    return "kaggle-t4" if "T4" in torch.cuda.get_device_name() else "cuda"


def _rng_state(device: str) -> dict:
    other = {"cuda": torch.cuda.get_rng_state, "mps": torch.mps.get_rng_state}.get(device)
    return {"cpu": torch.get_rng_state(), "device": other() if other else None}


def _set_rng_state(device: str, state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if state["device"] is not None:
        (torch.cuda if device == "cuda" else torch.mps).set_rng_state(state["device"])


class Prefetcher:
    """Builds batches on a background thread, in order, so the data order stays the sampler's."""

    def __init__(self, sampler, steps, depth=3):
        self.q, self.sampler, self.steps = queue.Queue(depth), sampler, steps
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            for _ in range(self.steps):
                self.q.put(self.sampler.next_batch())
        except BaseException as e:  # noqa: BLE001 - handed to the consumer
            self.q.put(e)

    def get(self):
        b = self.q.get()
        if isinstance(b, BaseException):
            raise b
        return b


# ----------------------------------------------------------------------------------------------- files of a run
def _check_out(out: Path) -> None:
    """D6's guard: run outputs never land in the committed tree. Inside a checkout only ``data/runs/`` is allowed."""
    for root in (out, *out.parents):
        if (root / ".git").exists():
            if not out.is_relative_to(root / "data" / "runs"):
                raise SystemExit(f"--out {out} is inside the repository {root}; write runs under its data/runs/ "
                                 f"or outside it")
            return


def _sha256(path: Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _shown(path: str | None) -> str | None:
    """A path as the manifest records it: relative to the working folder when it is under it, so no home folder."""
    if path is None:
        return None
    full = Path(path).resolve()
    return str(full.relative_to(Path.cwd())) if full.is_relative_to(Path.cwd()) else str(path)


def _write_atomically(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def find_checkpoints(out: Path) -> dict[int, Path]:
    matches = ((re.fullmatch(r"ckpt_(\d+)\.pt", path.name), path) for path in Path(out).glob("ckpt_*.pt"))
    return {int(match[1]): path for match, path in matches if match}


def prune_checkpoints(out: Path, named: list[int], keep: int = KEEP_ROLLING) -> None:
    """Delete all but the newest ``keep`` checkpoints; those at a ``named`` step are not counted and stay."""
    found = find_checkpoints(out)
    for step in sorted(set(found) - set(named))[:-keep]:
        found[step].unlink()


def disk_estimate(model, named: list[int]) -> dict:
    """Bytes of the files of a run: a checkpoint is the model, Muon's one buffer per 2D matrix and AdamW's two per
    other parameter, all fp32."""
    total = sum(p.numel() for p in model.parameters())
    matrices = sum(p.numel() for p in model.parameters() if p.ndim == 2)
    checkpoint = 4 * (total + matrices + 2 * (total - matrices))
    count = KEEP_ROLLING + len(named)
    return {"ckpt_bytes_estimate": checkpoint, "model_bytes_estimate": 4 * total, "max_checkpoints": count,
            "total_bytes_estimate": count * checkpoint + 4 * total}


def _log_rows(path: Path, first: int, last: int) -> list[str]:
    """The lines of steps ``first..last`` of a log. Later steps (run after the checkpoint we resume from) and the half
    line a killed process left are dropped; a missing step is an error."""
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            step = json.loads(line)["step"]
        except json.JSONDecodeError:
            continue
        if step <= last:
            kept.append((step, line))
    if [step for step, _ in kept] != list(range(first, last + 1)):
        raise SystemExit(f"{path}: does not have steps {first} to {last}, one line each, so this run cannot be resumed")
    return [line for _, line in kept]


def _code_hashes() -> dict[str, str]:
    return {p.name: _sha256(p) for p in sorted(_HERE.glob("*.py"))}


def _resume_mismatches(checkpoint: dict, code: dict[str, str], *, warn: bool = True) -> list[dict]:
    """What the process that goes on from ``checkpoint`` runs differently from the one that wrote it: warned about (by
    a branch in its own words, ``warn=False``) and recorded, not refused."""
    found = []
    if checkpoint["torch"] != torch.__version__:
        found.append({"step": checkpoint["step"], "key": "torch", "checkpoint": checkpoint["torch"],
                      "resumed_with": str(torch.__version__)})
    theirs = checkpoint["code_files_sha256"]
    if files := sorted(name for name in theirs.keys() | code.keys() if theirs.get(name) != code.get(name)):
        found.append({"step": checkpoint["step"], "key": "code_files_sha256", "files": files})
    for mismatch in found if warn else []:
        warnings.warn(f"resuming from a checkpoint of another {mismatch['key']}: {mismatch}", RuntimeWarning,
                      stacklevel=2)
    return found


def _warn_branch(parent_git: dict | None, mismatches: list[dict]) -> None:
    """A new branch's warnings: one for each thing its parent's training ran differently, and one if the parent's git
    state is dirty or unknown."""
    found = []
    for m in mismatches:
        was = f"files {m['files']}" if "files" in m else f"{m['checkpoint']} → {m['resumed_with']}"
        found.append(f"branched from a parent trained with another {m['key']}: {was} (at step {m['step']})")
    if parent_git is None:
        found.append("branched from a parent: the parent's git state was not recorded")
    elif parent_git["dirty"]:
        found.append(f"branched from a parent trained with uncommitted changes (commit {parent_git['commit']})")
    for message in found:
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def git_info() -> dict:
    """Commit and dirtiness of the checkout the code runs from; an installed package gives BDA_GIT_COMMIT."""
    def git(*args):
        return subprocess.run(["git", "-C", str(_HERE), *args], capture_output=True, text=True, timeout=20,
                              check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": os.environ.get("BDA_GIT_COMMIT", "unknown"), "dirty": None}


# --------------------------------------------------------------------------------------------------------------- data
def _load_tokenizer(path: str | None) -> tuple[str, int, int]:
    """``(sha256, vocab size, EOS id)`` of ``path``, else of the proxy tokenizer on record."""
    if path is None:
        from bda.tokenizer.e4b import load_proxy_tokenizer  # its imports are needed for this only
        path, _ = load_proxy_tokenizer()
    raw = Path(path).read_bytes()
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    vocab = tokenizer.get_vocab(with_added_tokens=True)
    return hashlib.sha256(raw).hexdigest(), max(vocab.values()) + 1, tokenizer.token_to_id(EOS)


def _shards(root: str, split: str, tokenizer_sha256: str) -> list:
    shards = discover_shards(root, split, tokenizer_sha256)
    if not shards:
        raise SystemExit(f"no {split} shards under {root}")
    for shard in shards:
        verify_shard(shard)
    return shards


def _pack_shards(shards) -> dict[str, list[list[str]]]:
    """Each pack's shards in the order the sampler reads them: a pack cursor means the same only on the same ones."""
    packs: dict[str, list[list[str]]] = {}
    for shard in sorted(shards, key=lambda s: s.stem.name):
        packs.setdefault(shard.pack_id, []).append([shard.stem.name, shard.manifest_sha256])
    return packs


def _check_same(path: Path, checkpoint: dict, here: dict) -> None:
    for key, value in here.items():
        if checkpoint[key] != value:
            raise SystemExit(f"{path}: cannot go on from this checkpoint: its {key} is {checkpoint[key]!r}, "
                             f"this run's is {value!r}")


# ---------------------------------------------------------------------------------------------------------------- run
def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m bda.proxy.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix", required=True, help="mix yaml (experiments/*/mix.yaml)")
    p.add_argument("--shards", required=True, help="folder holding the train shards (searched recursively)")
    p.add_argument("--eval-shards", help="folder of the eval shards: checked and recorded, scored after the run")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tokens", type=int, required=True, help="training tokens; with --branch-from, the new ones")
    p.add_argument("--rows", type=int, default=ROWS, help="rows per optimizer step")
    p.add_argument("--seq-len", type=int, default=SEQ_LEN)
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", help="tokenizer.json (default: the proxy tokenizer on record)")
    p.add_argument("--save-every", type=int, default=500, help="steps between rolling checkpoints")
    p.add_argument("--resume", action="store_true", help="go on from the newest checkpoint in --out")
    p.add_argument("--branch-from", help="checkpoint of a parent run")
    p.add_argument("--decay-start", type=int, help="with --branch-from: the step after which the rates decay")
    p.add_argument("--stop-after", type=int, help="checkpoint and stop after this step")
    p.add_argument("--replica", help="tag of a same-seed repeat run: recorded in the manifest, changes nothing else")
    for name, default in [("n-layer", 8), ("d-model", 512), ("n-head", 8), ("ffn-hidden", 1344)]:
        p.add_argument(f"--{name}", type=int, default=default, help="model size (change for tests only)")
    return p.parse_args(argv)


def main(argv=None) -> dict | None:
    """Run, and return the manifest; None if ``--stop-after`` ended the process before the run was finished."""
    a = parse_args(argv)
    t_run = time.time()
    out = Path(a.out).expanduser().resolve()
    _check_out(out)
    if (out / "run_manifest.json").exists():
        raise SystemExit(f"{out} already holds a finished run")
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("mps is not available")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    precision = resolve_precision(a.device, a.precision)
    step_tokens = a.rows * a.seq_len
    if a.tokens < step_tokens:
        raise SystemExit(f"--tokens {a.tokens} is less than one step ({step_tokens} tokens)")
    if a.save_every < 1:
        raise SystemExit("--save-every must be at least 1")
    if a.decay_start is not None and not a.branch_from and not a.resume:
        raise SystemExit("--decay-start is for a branch: give --branch-from too")
    if a.branch_from and a.decay_start is None:
        raise SystemExit("--branch-from needs --decay-start")

    found = find_checkpoints(out)
    if a.resume and not found:
        raise SystemExit(f"{out} has no checkpoint to resume from")
    if found and not a.resume:
        raise SystemExit(f"{out} holds an unfinished run (checkpoints at steps {sorted(found)}): give --resume")
    source = found[max(found)] if a.resume else Path(a.branch_from) if a.branch_from else None
    ckpt = torch.load(source, map_location="cpu", weights_only=True) if source else None
    if ckpt is not None and ckpt.get("format") != CKPT_FORMAT:
        raise SystemExit(f"{source}: not a {CKPT_FORMAT} checkpoint")

    code, git = _code_hashes(), git_info()  # as loaded: a long run may outlive an edit of the files
    if a.resume and (ckpt.get("git") or {}).get("dirty"):
        git = {**git, "dirty": True}  # an earlier segment of this run was not what its commit says
    tokenizer_sha256, vocab, eos = _load_tokenizer(a.tokenizer)
    mix = load_mix(a.mix)
    shards = _shards(a.shards, "train", tokenizer_sha256)
    eval_shards = _shards(a.eval_shards, "eval", tokenizer_sha256) if a.eval_shards else None
    cfg = ModelConfig(vocab_size=vocab, n_layer=a.n_layer, d_model=a.d_model, n_head=a.n_head,
                      ffn_hidden=a.ffn_hidden)
    platform = _platform(a.device)
    ns_dtype = ns_dtype_for(a.device)
    same_run = {"tokenizer_sha256": tokenizer_sha256, "seed": a.seed, "rows": a.rows, "seq_len": a.seq_len,
                "model_config": cfg.as_dict(), "precision": precision, "platform": platform,
                "ns_dtype": "bf16" if ns_dtype == torch.bfloat16 else "fp32"}

    # where this run stands: a new one, a resumed one (branched or not) or a new branch
    pack_shards = _pack_shards(shards)
    step0 = ckpt["step"] if a.resume else 0
    if a.resume:
        branch = ckpt["branch"]
        if a.branch_from and (branch is None or _sha256(a.branch_from) != branch["parent_sha256"]):
            raise SystemExit(f"{out}: was not branched from {a.branch_from}")
    elif ckpt is not None:
        branch = {"parent_sha256": _sha256(source), "parent_step": ckpt["step"],
                  "pending_tokens_dropped": ckpt["sampler_state"]["pending_tokens"],
                  "parent_git": ckpt.get("git"), "parent_torch": ckpt["torch"],  # B0's checkpoints have no git
                  "parent_mix_sha256": ckpt["mix_sha256"]}
        step0 = ckpt["step"]
    else:
        branch = None
    if branch is None:
        if a.decay_start is not None:
            raise SystemExit("--decay-start is for a branch: this run was not branched")
        run_start, schedule = 0, schedule_for(a.tokens, step_tokens)
    else:
        run_start = branch["parent_step"]
        total = run_start + a.tokens // step_tokens
        decay_start = a.decay_start if a.decay_start is not None else ckpt["schedule"]["decay_start"]
        if not run_start <= decay_start <= total:
            raise SystemExit(f"--decay-start {decay_start} is not between the branch step {run_start} and the last "
                             f"step {total}")
        schedule = {"total_steps": total, "warmup_steps": 0, "decay_start": decay_start, "checkpoint_steps": []}
    total, named = schedule["total_steps"], schedule["checkpoint_steps"]

    mismatches = []
    if a.resume:
        _check_same(source, ckpt, {**same_run, "mix_sha256": mix.sha256, "shard_set_sha256": shard_set_sha256(shards),
                                   "schedule": schedule})
        pack_shards = ckpt["pack_shards"]
        mismatches = ckpt["resume_mismatches"] + _resume_mismatches(ckpt, code)
    elif ckpt is not None:
        _check_same(source, ckpt, same_run)
        parent_packs = ckpt["pack_shards"]
        if differ := sorted(k for k, v in pack_shards.items() if k in parent_packs and parent_packs[k] != v):
            raise SystemExit(f"{source}: the shards of {differ} are not those the parent trained on, so its cursors "
                             f"mean nothing on them")
        pack_shards = {**parent_packs, **pack_shards}
        mismatches = ckpt["resume_mismatches"] + _resume_mismatches(ckpt, code, warn=False)
        _warn_branch(branch["parent_git"], mismatches)
    stop = total if a.stop_after is None else min(a.stop_after, total)
    if stop <= step0:
        raise SystemExit(f"--stop-after {a.stop_after}: the run is already at step {step0}")

    torch.manual_seed(a.seed)
    model = ProxyLM(cfg)  # initialised on the CPU: the same weights on every device
    params = model.n_params()
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    model.to(a.device)
    optimizers = build_optimizers(model, ns_dtype)
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    cursors = None
    if ckpt is not None:
        for name, optimizer in zip(("muon", "adamw"), optimizers, strict=True):
            optimizer.load_state_dict(ckpt[name])
        if scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        _set_rng_state(a.device, ckpt["rng"])
        cursors = ckpt["sampler_state"]["start_cursors" if a.resume else "pack_cursors"]  # where this run's draws began
    sampler = MixtureSampler(shards, mix, seed=a.seed, rows=a.rows, seq_len=a.seq_len, bos_id=eos, eos_id=eos,
                             start_cursors=cursors)
    try:  # the whole run, before a resume replays it and before anything is written
        supply_warnings = check_run(sampler, (total - run_start) * step_tokens)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if supply_warnings:
        warnings.warn(f"pools under the supply margin of {SUPPLY_MARGIN} x what this run draws (none is refused): "
                      f"{', '.join(row['pack'] for row in supply_warnings)}", RuntimeWarning, stacklevel=2)
    if a.resume:
        sampler.load_state_dict(ckpt["sampler_state"])  # replays the steps of this run
    skipped = ckpt["scaler_skipped_steps"] if a.resume else 0
    skips_in_a_row = ckpt["scaler_skips_in_a_row"] if a.resume else 0

    out.mkdir(parents=True, exist_ok=True)
    logs = (out / "metrics.jsonl", out / "composition.jsonl")
    if a.resume:
        for path, lines in [(path, _log_rows(path, run_start + 1, step0)) for path in logs]:
            _write_atomically(path, lambda tmp, lines=lines: tmp.write_text("".join(f"{x}\n" for x in lines),
                                                                            encoding="utf-8"))
    for stray in out.glob("*.tmp"):
        stray.unlink()
    disk = disk_estimate(model, named)
    arm = mix.name if branch is None else f"{mix.name}@{run_start}"  # a branch is never pooled with the plain mix
    print(f"[{arm} seed {a.seed}] {params['total'] / 1e6:.1f}M params, steps {step0 + 1}..{stop} of {total} x "
          f"{step_tokens} tokens, {a.device} {precision}; disk up to {disk['total_bytes_estimate'] / 1e9:.2f} GB "
          f"({disk['max_checkpoints']} checkpoints)", flush=True)

    stream = Prefetcher(sampler, stop - step0)
    peak, t_prev = 0, time.time()
    with logs[0].open("a" if a.resume else "w") as metrics, logs[1].open("a" if a.resume else "w") as composition:
        for step in range(step0 + 1, stop + 1):
            batch = stream.get()
            scale = lr_scale(step, total_steps=total, warmup_steps=schedule["warmup_steps"],
                             decay_start=schedule["decay_start"])
            for optimizer, rate in zip(optimizers, ("muon_lr", "adamw_lr"), strict=True):
                for group in optimizer.param_groups:
                    group["lr"] = OPTIM[rate] * scale
                optimizer.zero_grad(set_to_none=True)
            sync(a.device)
            t0 = time.time()
            x = torch.from_numpy(batch.inputs).to(a.device)
            y = torch.from_numpy(batch.targets).to(a.device)
            seg = torch.from_numpy(batch.seg).to(a.device)
            model.train()
            with autocast_for(a.device, precision):
                nll, _ = model.loss_sum(x, y, seg)
            mean = nll / step_tokens
            loss = float(mean.detach())
            check_scaler(0, 0, loss)  # before it can touch a weight
            (mean if scaler is None else scaler.scale(mean)).backward()
            peak = max(peak, mem_bytes(a.device))
            sync(a.device)
            t1 = time.time()
            norm, skip = optimizer_step(model, optimizers, scaler)
            sync(a.device)
            t2 = time.time()
            peak = max(peak, mem_bytes(a.device))
            skipped += skip
            skips_in_a_row = skips_in_a_row + 1 if skip else 0

            row = {"step": step, "loss": loss, "grad_norm": None if skip else norm, "lr_scale": scale,
                   "lr_muon": OPTIM["muon_lr"] * scale, "lr_adamw": OPTIM["adamw_lr"] * scale, "skipped": skip,
                   "scaler_scale": None if scaler is None else scaler.get_scale(),
                   "tokens_per_s": step_tokens / (t2 - t0), "step_s": t2 - t0, "wall_step_s": t2 - t_prev,
                   "optimizer_share": (t2 - t1) / (t2 - t0), "peak_mem_gb": peak / 2**30, "elapsed_s": t2 - t_run}
            metrics.write(json.dumps(row) + "\n")
            composition.write(json.dumps(
                {"step": step, "lane_tokens": batch.lane_tokens, "pack_tokens": batch.pack_tokens,
                 "docs_started": batch.docs_started, "pack_epochs": batch.pack_epochs,
                 "lane_segments": batch.lane_segments, "lane_seg_mean_len": batch.lane_seg_mean_len,
                 "lane_mean_ctx": batch.lane_mean_ctx, "ready_tokens": batch.ready_tokens}) + "\n")
            metrics.flush()  # both before a checkpoint that says these steps are done
            composition.flush()
            check_scaler(skipped, step - run_start, loss, skips_in_a_row)  # after the row, before a checkpoint
            if step % 50 == 0 or step in (step0 + 1, stop):
                print(f"step {step}/{total} loss {loss:.4f} lr x{scale:.3f} {row['tokens_per_s']:.0f} tok/s "
                      f"skipped {skipped} mem {peak / 2**30:.1f} GB", flush=True)
            if step < total and (step % a.save_every == 0 or step in named or step == stop):
                payload = {"format": CKPT_FORMAT, "step": step, "model": model.state_dict(),
                           "muon": optimizers[0].state_dict(), "adamw": optimizers[1].state_dict(),
                           "scaler": None if scaler is None else scaler.state_dict(), "rng": _rng_state(a.device),
                           "sampler_state": batch.state, "schedule": schedule, "mix_sha256": mix.sha256,
                           "shard_set_sha256": shard_set_sha256(shards), "pack_shards": pack_shards,
                           "scaler_skipped_steps": skipped, "scaler_skips_in_a_row": skips_in_a_row,
                           "branch": branch, "torch": str(torch.__version__), "code_files_sha256": code,
                           "resume_mismatches": mismatches, "git": git, **same_run}
                _write_atomically(out / f"ckpt_{step}.pt", lambda tmp, payload=payload: torch.save(payload, tmp))
                prune_checkpoints(out, named)
                t2 = time.time()  # the time to save is not part of the next step
            t_prev = t2

    if stop < total:
        print(f"stopped after step {stop}: {out}/ckpt_{stop}.pt", flush=True)
        return None
    _write_atomically(out / "model.pt", lambda tmp: torch.save(
        {"config": cfg.as_dict(), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
         "step": total, "seed": a.seed, "weights_name": arm}, tmp))
    rows = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    steady = [r["wall_step_s"] for r in rows if r["step"] > run_start + 20]  # the first 20 steps warm up
    paths = ("mix", "shards", "eval_shards", "out", "tokenizer", "branch_from")
    git_at_end = git_info()
    if git["dirty"]:  # as loaded, or in an earlier segment
        git_at_end["dirty"] = True
    manifest = {
        "arm": arm, "mix_name": mix.name, "seed": a.seed, "replica": a.replica, "git": git_at_end,
        "args": {k: _shown(v) if k in paths else v for k, v in vars(a).items()},
        "steps": total, "step_tokens": step_tokens, "total_tokens": total * step_tokens, "schedule": schedule,
        "weights_file": _shown(mix.path), "weights_sha256": mix.sha256, "lane_weights": mix.lanes,
        "code_files_sha256": code, "resume_mismatches": mismatches,
        "weights_file_sha256": {Path(mix.path).name: mix.sha256},
        "train_shards": len(shards),
        "train_shard_manifests_sha256": {s.stem.name: s.manifest_sha256 for s in shards},
        "train_shard_set_sha256": shard_set_sha256(shards),
        "eval_shard_set_sha256": shard_set_sha256(eval_shards) if eval_shards else None,
        "tokenizer_sha256": tokenizer_sha256, "vocab_size": vocab, "bos_id": eos, "eos_id": eos,
        "model": cfg.as_dict(), "params": params,
        "optimizer": {"name": "bda.proxy.muon.Muon + torch.optim.AdamW", "grouping": "all_2d_muon_0d_1d_adamw",
                      "muon_parameters": sum(p.numel() for p in model.parameters() if p.ndim == 2),
                      "adamw_parameters": sum(p.numel() for p in model.parameters() if p.ndim < 2)},
        "optim_config": OPTIM, "grad_clip": GRAD_CLIP, "torch": torch.__version__, "device": a.device,
        "device_name": torch.cuda.get_device_name() if a.device == "cuda" else a.device,
        "platform": platform, "precision": precision, "ns_dtype": same_run["ns_dtype"],
        "scaler_skipped_steps": skipped,
        "branch": branch and branch["parent_sha256"], "branch_parent_step": branch and branch["parent_step"],
        "branch_pending_tokens_dropped": branch and branch["pending_tokens_dropped"],
        "branch_parent_git": branch and branch.get("parent_git"),  # a branch resumed from older code has none
        "branch_parent_mix_sha256": branch and branch.get("parent_mix_sha256"),
        "max_epochs": mix.max_epochs,
        "supply_warnings": supply_warnings,  # packs under the margin; one past max_epochs is refused
        "pack_epochs": batch.pack_epochs, "first_step_loss": rows[0]["loss"], "final": rows[-1],
        "tokens_per_s_mean": step_tokens * len(steady) / sum(steady) if steady else None,
        "disk": disk, "model_sha256": _sha256(out / "model.pt"), "wall_s": time.time() - t_run,
    }
    _write_atomically(out / "run_manifest.json",
                      lambda tmp: tmp.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8"))
    print(f"done: {out}", flush=True)
    return manifest


if __name__ == "__main__":
    main()

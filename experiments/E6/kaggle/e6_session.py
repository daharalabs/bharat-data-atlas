"""Kaggle kernel of the E6 batches: the source-ablation arms, two runs a session (experiments/E6/BATCH_REQUEST.md).
Push it only after the owner's written yes for that batch. The batch and the session (and, for E6-4, the five arms) are
set in a copy of this file, never here. The kernel has internet on for git clone and pip.

It stops before training unless torch is 2.11, B0's on Kaggle: another image gets torch 2.11.0 from the cu130 index.
After a run is scored its two curve checkpoints are scored too and all its checkpoints are deleted; the pilot (E6-1)
also scores B0's curve points from the attached dataset of B0's runs.

Any re-push of a session (a job stopped or deferred, or the session died) needs that session's output attached to the
kernel (or saved as a dataset and added to dataset_sources): a finished run is then skipped, a partial one resumed.
Without it every run of the session trains again. Read session_report.json first: the kernel can end normally with a
failed, stopped or refused run in it.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# The commit of github.com/daharalabs/bharat-data-atlas that the session installs: on origin/main, with the E6 driver,
# the arm mixes and experiments/E6/results/pools.json. All zeros is the placeholder, and the kernel refuses to run on it:
# set it at PR time (and after any later change to src/ or to the mixes); the PR merges with a merge commit.
COMMIT = "8d67ce17e24f17b2a819d80a6b53c68ead85a387"  # main: the merge of PR #66 (the E6 control arm)
BATCH = "E6-1"
SESSION = "A"
TOP5 = ()  # E6-4 only: the five arm ids of experiments/E6/results/top5.json

SEEDS = (1234, 1235)
PILOT = "E6-1"
# The dilution control (frozen.md, amendment of 26 Dec 2026): every verdict is against it, so it runs in E6-2, and a
# third seed of the top five needs its third seed too.
CONTROL = "E6-control-fineweb2"
# one arm a session, both its seeds side by side
ARMS = {
    PILOT: ("E6-sangraha-verified",),
    "E6-2": (CONTROL, "E6-sangraha-synthetic", "E6-indiccorp-v2", "E6-madlad-400", "E6-hplt-3",
             "E6-nemotron-indic-specialized", "E6-wikipedia"),
    "E6-3": ("E6-sansad-debates", "E6-lok-sabha-qa", "E6-supreme-court-judgments", "E6-pralekha", "E6-pmindia",
             "E6-wikisource-indic", "E6-indian-english-slice"),
}
JOBS = {batch: {"ABCDEFG"[i]: tuple(f"{arm}:{seed}" for seed in SEEDS) for i, arm in enumerate(arms)}
        for batch, arms in ARMS.items()}
THIRD_BATCH, THIRD_SEED = "E6-4", 1236  # the third seed of the top five and the control, two runs a session

TOK_S = 12_985  # E0's probe on a T4, measured
# The driver's cap, setup not counted. The slowest T4 measured (12,422 tok/s) needs about 2.4 h for a run and its curve
# points; 2.7 h holds a run and its points on one about 11% slower still, and with the setup stays under the push's
# -t 10800 (the 3.0 h ceiling)
MAX_HOURS = 2.7
CURVE_STEPS = "4272,5188"  # the checkpoints a 100M-token run keeps: 70M tokens and the start of the decay
CURVE_DOCS = 100  # documents of each eval slice at a curve point
TORCH_PIN = "2.11.0"  # B0's torch on Kaggle (2.11.0+cu130); a study holds one torch minor
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"

# --- bootstrap ---
REPO = "https://github.com/daharalabs/bharat-data-atlas"
CLONE = Path("/tmp/bharat-data-atlas")  # outside WORK, so it is not saved with the output
VENV = Path("/tmp/venv")
WORK = Path("/kaggle/working")
NEEDS = {"tokenizers": "tokenizers>=0.21,<1", "pyarrow": "pyarrow", "numpy": "numpy", "pandas": "pandas",
         "yaml": "pyyaml"}
CHECK = "needs = " + repr(NEEDS) + """
import importlib.util, inspect, json
out = {"torch": None, "muon": False, "missing": [r for m, r in needs.items() if importlib.util.find_spec(m) is None]}
if importlib.util.find_spec("torch"):
    import torch
    muon = getattr(torch.optim, "Muon", None)
    out.update(torch=torch.__version__, muon=bool(muon) and "adjust_lr_fn" in inspect.signature(muon).parameters)
print(json.dumps(out))
"""


MIN_FREE_BYTES = 8 * 10**9  # two runs at the peak of a save take about 5 GB
GPU_CHECK = """
import json, torch
out = {"cuda": torch.cuda.is_available(), "names": [], "matmul": []}
if out["cuda"]:
    for i in range(torch.cuda.device_count()):
        out["names"].append(torch.cuda.get_device_name(i))
        try:
            a = torch.ones(8, 8, device=f"cuda:{i}", dtype=torch.float16)
            out["matmul"].append(float((a @ a).sum()) == 512.0 or "wrong result")
        except Exception as error:
            out["matmul"].append(f"{type(error).__name__}: {error}")
print(json.dumps(out))
"""


def check_gpus(python):
    """What is wrong with the GPUs as ``python``'s torch sees them; an empty list if it is two T4s that compute."""
    done = subprocess.run([python, "-c", GPU_CHECK], capture_output=True, text=True, check=False)
    if done.returncode:
        return [f"torch cannot be used: {done.stderr.strip()[-2000:]}"]
    found = json.loads(done.stdout.splitlines()[-1])
    if not found["cuda"]:
        return ["torch.cuda.is_available() is False: is the GPU accelerator on?"]
    problems = []
    if len(found["names"]) != 2:
        problems.append(f"expected 2 GPUs, found {len(found['names'])}: {found['names']}")
    if other := [gpu for gpu in found["names"] if "T4" not in gpu]:
        problems.append(f"not T4: {other}")
    problems += [f"fp16 matmul on GPU {i}: {result}" for i, result in enumerate(found["matmul"]) if result is not True]
    return problems


def stop_on(problems):
    if problems:
        raise SystemExit("preflight failed, nothing was trained:\n- " + "\n- ".join(problems))


def preflight():
    """Fail in the first seconds, before anything is fetched or installed."""
    problems = []
    if sys.version_info < (3, 10):  # noqa: UP036 - the image's Python is not the project's
        problems.append(f"Python {sys.version_info[0]}.{sys.version_info[1]}: the setup needs 3.10 or newer")
    if (free := shutil.disk_usage(WORK).free) < MIN_FREE_BYTES:
        problems.append(f"{free / 1e9:.1f} GB free in {WORK}, under {MIN_FREE_BYTES / 1e9:.0f} GB")
    stop_on(problems + check_gpus(sys.executable))


def run(*command):
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def check(python):
    done = subprocess.run([python, "-c", CHECK], capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


def jobs():
    """The jobs of BATCH and SESSION; stops on a setting that names none."""
    if BATCH == THIRD_BATCH:
        if len(set(TOP5)) != 5 or CONTROL in TOP5:
            raise SystemExit(f"preflight failed, nothing was trained: {THIRD_BATCH} needs TOP5, the five arm ids "
                             f"(not {CONTROL}, which is added)")
        third = (*TOP5, CONTROL)
        sessions = {"ABC"[i]: tuple(f"{arm}:{THIRD_SEED}" for arm in third[2 * i:2 * i + 2]) for i in range(3)}
    else:
        sessions = JOBS.get(BATCH, {})
    if SESSION not in sessions:
        raise SystemExit(f"preflight failed, nothing was trained: there is no session {SESSION!r} of batch {BATCH!r}")
    return sessions[SESSION]


def setup():
    """The repository at COMMIT beside torch 2.11 (in a Python 3.12 environment where the image's Python is older).
    Returns the interpreter to use."""
    if not CLONE.exists():
        run("git", "clone", "--quiet", REPO, str(CLONE))
    run("git", "-C", str(CLONE), "checkout", "--quiet", COMMIT)
    if sys.version_info >= (3, 12):  # noqa: UP036 - the image's Python is not the project's
        python, pip = sys.executable, [sys.executable, "-m", "pip", "install", "--quiet"]
    else:
        run(sys.executable, "-m", "pip", "install", "--quiet", "uv")
        run(sys.executable, "-m", "uv", "venv", "--python", "3.12", str(VENV))
        python = str(VENV / "bin" / "python")
        pip = [sys.executable, "-m", "uv", "pip", "install", "--python", python]
    wanted = TORCH_PIN.rsplit(".", 1)[0] + "."  # the minor version
    before = check(python)
    reinstall = not str(before["torch"]).startswith(wanted)
    if reinstall:
        run(*pip, f"torch=={TORCH_PIN}", "--index-url", TORCH_INDEX)
    if before.get("missing"):
        run(*pip, *before["missing"])
    run(*pip, "--no-deps", "-e", str(CLONE))
    after = check(python)
    if not str(after["torch"]).startswith(wanted):
        raise SystemExit(f"nothing was trained: torch is {after['torch']} (the image's was {before['torch']}), and E6 "
                         f"needs torch {wanted}x as B0 had ({TORCH_PIN} from {TORCH_INDEX})")
    if not after["muon"]:
        raise SystemExit(f"torch {after['torch']} has no Muon")
    stop_on(check_gpus(python))  # again: the torch the run uses may not be the image's
    record = {"commit": COMMIT, "image_python": sys.version.split()[0], "image_torch": before["torch"],
              "torch": after["torch"], "installed_torch": reinstall}
    (WORK / "environment.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record, flush=True)
    return python


def drive(python, *args):
    experiments = CLONE / "experiments"
    command = [python, "-m", "bda.proxy.kaggle", "--input", "/kaggle/input", "--work", str(WORK),
               "--experiments", str(experiments), "--mix-dir", str(experiments / "E6" / "arms"), *args]
    return subprocess.run(command, check=False, cwd=CLONE, env={**os.environ, "BDA_GIT_COMMIT": COMMIT}).returncode


def main():
    if not COMMIT.strip("0"):
        raise SystemExit("preflight failed, nothing was trained: COMMIT is still the placeholder")
    session = jobs()
    preflight()
    python = setup()
    args = ["--jobs", ",".join(session), "--tok-s", str(TOK_S), "--max-hours", str(MAX_HOURS),
            "--curve-steps", CURVE_STEPS, "--curve-docs", str(CURVE_DOCS), "--prune-after-score"]
    if BATCH == PILOT:
        args += ["--score-checkpoints", "/kaggle/input"]  # B0's own curve, from the attached dataset of its runs
    code = drive(python, *args)
    kept = ("runs/*/*/model.pt", "runs/*/*/ckpt_*.pt", "runs/*/*/eval_curve/*/eval.json")
    if code and not any(any(WORK.glob(pattern)) for pattern in kept):
        raise SystemExit(code)  # nothing to keep: let the version fail
    if code:
        print("SESSION FAILED: read session_report.json and logs/. The kernel ends normally so that its output is kept. "
              "Push again only with this output attached.")


if __name__ == "__main__":
    main()

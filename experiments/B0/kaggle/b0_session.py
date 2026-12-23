"""Kaggle kernel of batch 2: B0, three seeds, one a GPU (experiments/B0/BATCH_REQUEST.md). Push it only after the
owner's approval, once batch 1's numbers are in. Session A runs seeds 1234 and 1235, session B seed 1236.

To go on after a session that died, attach its output to the kernel (or save it as a dataset and add that to
dataset_sources) and push the same SESSION again: a finished run is skipped, a partial one resumed. Read
session_report.json first: the kernel can end normally with a failed run in it.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

# The commit of github.com/daharalabs/bharat-data-atlas that the session installs. It must be pushed before the
# kernel is, and moved after any later change to src/ or to the mix.
COMMIT = "be7cd87e5bffa9df8b1de3c7157acc4e588be0da"
SESSION = "A"
SEEDS = {"A": (1234, 1235), "B": (1236,)}
TOK_S = 15_000  # replace with "tok_s_for_batch_2" of batch 1's kaggle_t4.json
MAX_HOURS = 2.5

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


def run(*command):
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def check(python):
    done = subprocess.run([python, "-c", CHECK], capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


def setup():
    """The repository at COMMIT, installed beside the image's torch (or torch 2.16.0 where that has no Muon; in a
    Python 3.12 environment where the image's Python is older). Returns the interpreter to use."""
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
    before = check(python)
    if not before["muon"]:
        run(*pip, "torch==2.16.0")
    if before.get("missing"):
        run(*pip, *before["missing"])
    run(*pip, "--no-deps", "-e", str(CLONE))
    after = check(python)
    if not after["muon"]:
        raise SystemExit(f"torch {after['torch']} has no Muon")
    record = {"commit": COMMIT, "image_python": sys.version.split()[0], "image_torch": before["torch"],
              "torch": after["torch"], "installed_torch": not before["muon"]}
    (WORK / "environment.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record, flush=True)
    return python


def drive(python, *args):
    command = [python, "-m", "bda.proxy.kaggle", "--input", "/kaggle/input", "--work", str(WORK),
               "--experiments", str(CLONE / "experiments"), *args]
    return subprocess.run(command, check=False, cwd=CLONE, env={**os.environ, "BDA_GIT_COMMIT": COMMIT}).returncode


# --- bootstrap ---


def main():
    python = setup()
    jobs = ",".join(f"B0:{seed}" for seed in SEEDS[SESSION])
    code = drive(python, "--jobs", jobs, "--tok-s", str(TOK_S), "--max-hours", str(MAX_HOURS))
    if code and not any(WORK.glob("runs/*/*/ckpt_*.pt")):
        raise SystemExit(code)  # nothing to keep: let the version fail
    if code:
        print("SESSION FAILED: read session_report.json and logs/. The kernel ends normally so that its output, "
              "with the checkpoints, is kept.")


if __name__ == "__main__":
    main()

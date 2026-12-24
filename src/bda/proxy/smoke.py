"""Judge the Mac smoke run and write what it measured (Task 11; ``experiments/B0/smoke_mac.sh`` makes the runs).

    python -m bda.proxy.smoke --runs data/runs/smoke --stop-after 500 --out experiments/B0/results \\
        --e0 experiments/E0/results

Reads ``<runs>/control`` (uninterrupted), ``<runs>/resumed`` (from the control's checkpoint of step ``--stop-after``),
``<runs>/step0`` (the untrained model's scores) and ``<runs>/control/eval``. Writes ``resume_check.json`` to ``<runs>``
and ``--out``, ``smoke_mac.json`` (the verdict of ``bda.proxy.analyze.smoke_verdict``) to ``--out``, and the real-step
throughput of the control run to ``--e0``/mps_realstep_65536.json and ``--e0``/../calibration.json. Exits 1 if a check
fails.
"""
import argparse
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import pandas as pd

from bda.proxy import analyze

FIRST_STEADY_STEP = 21  # the steps before it warm up
SLICES = 18


def realstep(rows: list[dict], step_tokens: int) -> dict:
    """Throughput of ``train.py``'s own steps from ``FIRST_STEADY_STEP`` on. ``realstep_tok_s`` is over the wall time
    of each step (loader and prefetch included, checkpoint saves not), ``step_tok_s`` without the wait for a batch."""
    steady = [r for r in rows if r["step"] >= FIRST_STEADY_STEP]
    wall, compute = sum(r["wall_step_s"] for r in steady), sum(r["step_s"] for r in steady)
    return {"realstep_tok_s": step_tokens * len(steady) / wall, "step_tok_s": step_tokens * len(steady) / compute,
            "median_wall_tok_s": median(step_tokens / r["wall_step_s"] for r in steady),
            "optimizer_share": sum(r["optimizer_share"] * r["step_s"] for r in steady) / compute,
            "peak_mem_gb": max(r["peak_mem_gb"] for r in rows), "first_step": steady[0]["step"],
            "last_step": steady[-1]["step"]}


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def _slices(folder: Path) -> dict[str, float]:
    table = pd.read_csv(folder / "slices.csv")
    return {row.slice: float(row.bpb) for row in table.itertuples() if row.slice not in ("indic_mean", "pooled")}


def power_state() -> str:
    """What the Mac runs on now, as ``pmset`` says it."""
    try:
        said = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return "power source unknown"
    if "'AC Power'" in said:
        return "on mains power"
    return "on battery power" if "'Battery Power'" in said else "power source unknown"


def _chip() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
        ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                 check=True).stdout) // 2**30
    except (OSError, subprocess.SubprocessError):
        return platform.machine()
    return f"{chip}, {ram} GB"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bda.proxy.smoke", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--stop-after", type=int, required=True, help="the step of the checkpoint the resumed run went on from")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--e0", type=Path, required=True, help="experiments/E0/results")
    a = p.parse_args(argv)
    control = a.runs / "control"
    manifest, scored = _json(control / "run_manifest.json"), _json(control / "eval" / "eval.json")
    untrained = _json(a.runs / "step0" / "eval.json")
    for key in ("eval_shard_set_sha256", "tokenizer_sha256", "window", "stride", "device", "precision"):
        if untrained[key] != scored[key]:
            raise SystemExit(f"{a.runs}: step 0 and the trained model were not scored alike ({key})")
    if scored["model_sha256"] != manifest["model_sha256"]:
        raise SystemExit(f"{control}: eval/ holds the scores of another model")

    record = analyze.resume_record(control, a.runs / "resumed", stop_after=a.stop_after)
    for folder in (a.runs, a.out):
        _write(folder / analyze.RESUME_RECORD, record)
    rows = analyze._jsonl(control / "metrics.jsonl")
    step0, final = _slices(a.runs / "step0"), _slices(control / "eval")
    if len(final) != SLICES:
        raise SystemExit(f"{control}: {len(final)} eval slices, not {SLICES}")
    verdict = analyze.smoke_verdict(rows, step0, final, manifest["vocab_size"], _json(a.runs / analyze.RESUME_RECORD))

    setup = (f"measured: proxy LM, {manifest['params']['total']:,} parameters, vocabulary {manifest['vocab_size']:,}; "
             f"B0 mix sha256 {manifest['weights_sha256']}; train shard set sha256 {manifest['train_shard_set_sha256']}; "
             f"eval shard set sha256 {scored['eval_shard_set_sha256']}; tokenizer sha256 {manifest['tokenizer_sha256']}; "
             f"seed {manifest['seed']}; {manifest['total_tokens']:,} tokens ({manifest['steps']} steps of "
             f"{manifest['args']['rows']} x {manifest['args']['seq_len']}), warmup "
             f"{manifest['schedule']['warmup_steps']}, decay from step {manifest['schedule']['decay_start']}; "
             f"{_chip()}, {power_state()} (read when this was written); {manifest['precision']} (Newton-Schulz {manifest['ns_dtype']}), torch "
             f"{manifest['torch']}; code {manifest['git']['commit'][:10]}"
             f"{' with uncommitted changes' if manifest['git']['dirty'] else ''}; "
             f"{datetime.now(UTC).date().isoformat()} (UTC)")
    loss_100 = [sum(r["loss"] for r in rows[i:i + 100]) / len(rows[i:i + 100]) for i in range(0, len(rows), 100)]
    _write(a.out / "smoke_mac.json", {
        "tag": "measured", "setup": setup, **verdict,
        "mean_loss_by_100_steps": loss_100,
        "tok_per_s_by_100_steps": [manifest["step_tokens"] * len(rows[i:i + 100])
                                   / sum(r["wall_step_s"] for r in rows[i:i + 100]) for i in range(0, len(rows), 100)],
        "bpb": {name: {"step0": step0[name], "final": final[name]} for name in sorted(final)},
    })

    speed = realstep(rows, manifest["step_tokens"])
    bench = _json(a.e0 / "mps_65536.json")
    _write(a.e0 / "mps_realstep_65536.json", {
        "tag": "measured", "setup": setup,
        "what": "train.py's own steps (Muon and AdamW, bf16, segment masks, loader and prefetch), after warmup; "
                "peak_mem_gb is the largest MPS driver allocation sampled, in GiB",
        **speed, "device": "mps", "vocab": manifest["vocab_size"], "torch": manifest["torch"],
        "rows": manifest["args"]["rows"], "seq_len": manifest["args"]["seq_len"],
    })
    path = a.e0.parent / "calibration.json"
    _write(path, {"mac_mps_64k": {"bench_tok_s": round(bench["tok_per_s"]),
                                  "realstep_tok_s": round(speed["realstep_tok_s"]),
                                  "peak_mem_gb": round(speed["peak_mem_gb"], 2), "torch": manifest["torch"]},
                  "kaggle_t4": _json(path)["kaggle_t4"] if path.exists() else None})

    for name, check in verdict["checks"].items():
        print(f"{name}: {'passed' if check['passed'] else 'FAILED'} {json.dumps(check)}")
    print(f"real step: {speed['realstep_tok_s']:.0f} tok/s, optimizer share {speed['optimizer_share']:.3f}, peak "
          f"{speed['peak_mem_gb']:.1f} GiB")
    print(f"smoke: {'passed' if verdict['passed'] else 'FAILED'}")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

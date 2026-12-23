"""Training throughput of the proxy model: forward, backward and an AdamW step on random token batches.

python -m bda.proxy.bench --device mps --vocab 131072 --steps 60 --out rate.json

Random tokens and plain causal attention, so the rate is that of the model on the device: an upper bound, not a
training rate. It has no data loader, no segment mask, no Muon (AdamW only) and no evaluation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from bda.proxy.model import ModelConfig, ProxyLM, autocast_ctx


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _memory_bytes(device: str) -> int:
    """MPS: the driver's allocation now (the caller keeps the maximum of the per-step samples). CUDA: the peak since the
    last reset. CPU: not measured, 0."""
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    if device == "cuda":
        return torch.cuda.max_memory_allocated()
    return 0


def measure_throughput(
    cfg: ModelConfig,
    device: str,
    rows: int = 16,
    seq_len: int = 1024,
    steps: int = 30,
    warmup: int = 5,
    autocast: str = "auto",
) -> dict:
    """Time `steps` training steps after `warmup` untimed ones. tok_per_s is rows * seq_len * steps / elapsed."""
    torch.manual_seed(0)
    model = ProxyLM(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    peak = 0

    def train_step() -> None:
        nonlocal peak
        batch = torch.randint(0, cfg.vocab_size, (rows, seq_len + 1), generator=gen).to(device)
        with autocast_ctx(device, autocast):
            nll, n = model.loss_sum(batch[:, :-1], batch[:, 1:])
        (nll / n).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        peak = max(peak, _memory_bytes(device))

    for _ in range(warmup):
        train_step()
    _sync(device)
    if device == "cuda":  # the CUDA peak then covers the timed loop only
        torch.cuda.reset_peak_memory_stats()
        peak = 0
    start = time.perf_counter()
    for _ in range(steps):
        train_step()
    _sync(device)
    elapsed = time.perf_counter() - start

    return {
        "tok_per_s": rows * seq_len * steps / elapsed,
        "peak_mem_bytes": peak,
        "params": model.n_params(),
        "device": device,
        "vocab": cfg.vocab_size,
        "torch": torch.__version__,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Training throughput of the proxy model.")
    ap.add_argument("--vocab", type=int, default=ModelConfig.vocab_size)
    ap.add_argument("--device", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    result = measure_throughput(ModelConfig(vocab_size=a.vocab), a.device, rows=a.rows, seq_len=a.seq_len, steps=a.steps)
    result |= {"rows": a.rows, "seq_len": a.seq_len, "steps": a.steps}
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

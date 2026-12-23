"""``torch.optim.Muon`` with the Newton-Schulz iteration in a chosen dtype.

torch's Muon always iterates in bfloat16. A T4 has no bf16 of its own, so there the same iteration runs in fp32. With
``ns_dtype=torch.bfloat16`` the step is torch's own code. The other path is the iteration of ``torch/optim/_muon.py``
in ``ns_dtype``, with the same momentum, Nesterov, coefficients, ``sqrt(max(1, rows / cols))`` rate scaling and
optimizer state, so a checkpoint reads the same either way.
"""
import math

import torch


def _orthogonalize(update: torch.Tensor, coefficients, steps: int, eps: float, dtype: torch.dtype) -> torch.Tensor:
    a, b, c = coefficients
    x = update.to(dtype=dtype, copy=True)
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x.div_(x.norm().clamp(min=eps))  # a spectral norm of at most 1
    for _ in range(steps):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.T if tall else x


class Muon(torch.optim.Muon):
    def __init__(self, params, *, ns_dtype: torch.dtype, **kwargs):
        if kwargs.get("adjust_lr_fn") not in (None, "original"):
            raise ValueError('this Muon scales the rate as torch\'s "original" only')
        super().__init__(params, **kwargs)
        self.ns_dtype = ns_dtype

    @torch.no_grad()
    def step(self, closure=None):
        if self.ns_dtype == torch.bfloat16:
            return super().step(closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            momentum, lr = group["momentum"], float(group["lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - momentum)
                update = p.grad.lerp(buf, momentum) if group["nesterov"] else buf
                update = _orthogonalize(update, group["ns_coefficients"], group["ns_steps"], group["eps"],
                                        self.ns_dtype)
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-lr * math.sqrt(max(1, p.shape[0] / p.shape[1])))
        return loss

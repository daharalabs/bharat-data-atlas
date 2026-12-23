"""Our Muon variant: torch's, but with the Newton-Schulz iteration in a chosen dtype (a T4 has no bf16 of its own)."""
import math

import pytest
import torch

from bda.proxy.muon import Muon

SETTINGS = {"lr": 0.1, "momentum": 0.95, "nesterov": True, "ns_steps": 5, "weight_decay": 0.0,
            "adjust_lr_fn": "original"}


def torch_formula(g: torch.Tensor) -> torch.Tensor:
    """torch.optim.Muon's Newton-Schulz iteration, written out, in fp32."""
    a, b, c = 3.4445, -4.775, 2.0315
    x = g.T.clone() if g.shape[0] > g.shape[1] else g.clone()
    x = x / x.norm().clamp(min=1e-7)
    for _ in range(5):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if g.shape[0] > g.shape[1] else x


def steps(cls, shape, n=2, **kwargs):
    """A parameter after ``n`` steps on fixed random gradients, and those gradients."""
    g = torch.Generator().manual_seed(0)
    param = torch.nn.Parameter(torch.randn(shape, generator=g))
    start = param.detach().clone()
    optimizer = cls([param], **SETTINGS, **kwargs)
    grads = [torch.randn(shape, generator=g) for _ in range(n)]
    for grad in grads:
        param.grad = grad.clone()
        optimizer.step()
    return start, param.detach(), grads, optimizer


@pytest.mark.parametrize("shape", [(12, 5), (5, 12)])
def test_fp32_path_matches_torchs_formula(shape):
    start, param, grads, optimizer = steps(Muon, shape, ns_dtype=torch.float32)
    expected, buf = start.clone(), torch.zeros(shape)
    lr = 0.1 * math.sqrt(max(1, shape[0] / shape[1]))  # torch's "original" scaling
    for grad in grads:
        buf.lerp_(grad, 1 - 0.95)
        expected -= lr * torch_formula(grad.lerp(buf, 0.95))  # Nesterov
    torch.testing.assert_close(param, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(optimizer.state_dict()["state"][0]["momentum_buffer"], buf, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(12, 5), (5, 12)])
def test_bf16_path_is_torchs_own_muon(shape):
    _, ours, _, mine = steps(Muon, shape, ns_dtype=torch.bfloat16)
    _, theirs, _, reference = steps(torch.optim.Muon, shape)
    assert torch.equal(ours, theirs)
    assert mine.state_dict()["param_groups"] == reference.state_dict()["param_groups"]


def test_fp32_and_bf16_iterations_give_the_same_direction():
    shape = (64, 48)
    start, single, _, _ = steps(Muon, shape, n=1, ns_dtype=torch.float32)
    _, half, _, _ = steps(Muon, shape, n=1, ns_dtype=torch.bfloat16)
    a, b = (single - start).flatten(), (half - start).flatten()
    assert torch.nn.functional.cosine_similarity(a, b, dim=0) > 0.99
    assert not torch.equal(a, b)  # they are two computations, not one


def test_refuses_another_rate_scaling():
    with pytest.raises(ValueError, match="original"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_dtype=torch.float32, adjust_lr_fn="match_rms_adamw")

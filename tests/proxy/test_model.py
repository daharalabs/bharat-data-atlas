# Three tests vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/tests/test_model.py (PR #1046, author Sourav Dhar;
# co-work Kunal Sinha, Vijay Patil).
import math

import torch

from bda.proxy.model import ModelConfig, ProxyLM

SMALL = ModelConfig(vocab_size=300, n_layer=2, d_model=64, n_head=4, ffn_hidden=128)


def test_param_count_of_the_proxy():
    m = ProxyLM(ModelConfig())  # L=8, d=512, 8 heads, vocab 131,072
    n = m.n_params()
    print("params", n)
    assert 49e6 <= n["total"] <= 100e6
    assert abs(n["total"] - 92.0e6) < 0.3e6  # plan: ~92M total
    assert abs(n["non_embedding"] - 25e6) < 1e6  # plan: ~25M non-embedding
    assert n["embedding"] == 131072 * 512
    assert not hasattr(m, "lm_head")  # tied: the embedding is the head


def test_initial_loss_is_ln_vocab_not_486():
    torch.manual_seed(0)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=2, d_model=128, n_head=4, ffn_hidden=320))
    x = torch.randint(1, 900, (4, 64))
    nll, n = m.loss_sum(x, x.roll(-1, 1), None)
    assert n == 256
    assert abs(float(nll.detach()) / n - math.log(131072)) < 0.5  # ~11.8, a default N(0,1) embedding gives ~486


def test_no_attention_across_segments():
    torch.manual_seed(0)
    m = ProxyLM(SMALL).eval()
    x = torch.randint(0, 300, (1, 24))
    seg = torch.tensor([[0] * 10 + [1] * 14])
    h1 = m.hidden(x, seg)
    x2 = x.clone()
    x2[0, :10] = torch.randint(0, 300, (10,))  # change segment 0 entirely
    h2 = m.hidden(x2, seg)
    assert torch.allclose(h1[0, 10:], h2[0, 10:], atol=1e-6)  # segment 1 is unaffected
    assert not torch.allclose(h1[0, :10], h2[0, :10])
    # without the segment mask the later positions do depend on the earlier ones
    assert not torch.allclose(m.hidden(x, None)[0, 10:], m.hidden(x2, None)[0, 10:], atol=1e-6)

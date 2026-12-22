from bda.proxy.bench import measure_throughput
from bda.proxy.model import ModelConfig


def test_bench_returns_positive_rate_on_cpu():
    cfg = ModelConfig(vocab_size=300, n_layer=2, d_model=64, n_head=4, ffn_hidden=128)
    r = measure_throughput(cfg, "cpu", rows=2, seq_len=64, steps=3, warmup=1)
    assert r["tok_per_s"] > 0
    assert r["params"]["total"] > 0
    assert set(r) == {"tok_per_s", "peak_mem_bytes", "params", "device", "vocab", "torch"}

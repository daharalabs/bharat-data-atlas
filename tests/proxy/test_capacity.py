"""Pool capacity: the expected draw of each pack, the supply rule, and the refusal of a run that would wrap one."""
import json
import math
import warnings
from pathlib import Path

import pytest
import yaml
from tokenizers import Tokenizer

from bda.proxy import capacity
from bda.proxy.mixture import MixtureSampler, PackStream, load_mix
from bda.proxy.shards import write_shard

B0_MIX = Path("experiments/B0/mix.yaml")
B0_POOLS = Path("experiments/B0/results/pools.json")
E18_MIX = Path("tests/proxy/fixtures/e18_b.yaml")
E18_JSON = Path("experiments/M4/capacity_e18.json")
B0_TOKENS = 99_991_552  # 6,103 steps of 16,384
E18_TOKENS = 14_991_360  # the 915 steps from 5,188 to 6,103


def b0_train() -> tuple[dict[str, int], dict[str, str]]:
    rows = [s for s in json.loads(B0_POOLS.read_text(encoding="utf-8"))["shards"] if s["split"] == "train"]
    return {s["name"]: s["tokens"] for s in rows}, {s["name"]: s["lane"] for s in rows}


def test_pack_draws_b0():
    pool, lane_of = b0_train()
    mix = load_mix(B0_MIX)
    draws = capacity.pack_draws(mix, pool, lane_of, B0_TOKENS)
    assert set(draws) == set(pool)
    assert draws["fineweb-edu"] == pytest.approx(54_995_354, abs=1)
    assert draws["code"] == pytest.approx(14_998_733, abs=1)
    assert draws["finemath"] == draws["pes2o"] == pytest.approx(7_499_366, abs=1)
    for name, weight in mix.packs["indic"].items():
        assert draws[name] == pytest.approx(0.15 * B0_TOKENS * weight, abs=1)
    assert sum(draws.values()) == pytest.approx(B0_TOKENS, abs=1)


def test_b0_does_not_wrap():  # and keeps the margin it was built with
    report = capacity.capacity_report(B0_MIX, B0_POOLS, tokens=B0_TOKENS)
    pool, _ = b0_train()
    # the train packs only: "code" is also the name of an eval shard
    assert {row["pack"]: row["pool_tokens"] for row in report} == pool
    assert all(row["fill"] < 1 / 1.1 + 1e-6 and not row["wraps"] and not row["short"] for row in report)
    assert [row["fill"] for row in report] == sorted((row["fill"] for row in report), reverse=True)
    capacity.refuse_wrapping(report)  # does not raise
    capacity.refuse_short(report)


def test_the_supply_rule():
    # an E6 arm lane: 10% of a 100M run is 9,999,155 delivered, so the pool needs 10,999,071
    draw = 0.10 * B0_TOKENS
    assert capacity.required_pool_tokens(draw) == 10_999_071
    assert capacity.required_pool_tokens(10_000_000) == 11_000_000  # no float rounding up
    assert capacity.required_pool_tokens(10_000_000, margin=1.0) == 10_000_000


def arm_files(tmp_path, pool_tokens: int) -> tuple[Path, Path]:
    """B0's mix scaled by 0.9 with a lane ``e6.x`` of 0.10, and B0's pools with a pool of ``pool_tokens`` for it."""
    mix = yaml.safe_load(B0_MIX.read_text(encoding="utf-8"))
    mix["lanes"] = {lane: round(w * 0.9, 6) for lane, w in mix["lanes"].items()} | {"e6.x": 0.10}
    mix["name"] = "E6-x"
    mix_path, pools_path = tmp_path / "mix.yaml", tmp_path / "pools.json"
    mix_path.write_text(yaml.safe_dump(mix), encoding="utf-8")
    pools = json.loads(B0_POOLS.read_text(encoding="utf-8"))
    pools["shards"].append({"split": "train", "name": "e6.x", "lane": "e6.x", "tokens": pool_tokens})
    pools_path.write_text(json.dumps(pools), encoding="utf-8")
    return mix_path, pools_path


def test_capacity_flags_wrapping_arm_pack(tmp_path):
    report = capacity.capacity_report(*arm_files(tmp_path, 8_000_000), tokens=B0_TOKENS)
    assert [row["pack"] for row in report if row["wraps"]] == ["e6.x"]
    with pytest.raises(ValueError, match=r"e6\.x: pool 8,000,000, needs 9,999,155") as refused:
        capacity.refuse_wrapping(report)
    assert "fineweb" not in str(refused.value)


@pytest.mark.parametrize(("pool", "wraps", "short"), [(9_999_155, True, True), (9_999_156, False, True),
                                                      (10_999_070, False, True), (10_999_071, False, False)])
def test_a_wrap_is_refused_at_the_draw_and_a_pool_is_built_to_the_margin(tmp_path, pool, wraps, short):
    report = capacity.capacity_report(*arm_files(tmp_path, pool), tokens=B0_TOKENS)  # the draw is 9,999,155.2
    row = {row["pack"]: row for row in report}["e6.x"]
    assert (row["wraps"], row["short"]) == (wraps, short)
    for refuse, refused, says in [(capacity.refuse_wrapping, wraps, "would wrap: e6"),
                                  (capacity.refuse_short, short, "under the supply margin: e6")]:
        if refused:
            with pytest.raises(ValueError, match=says):
                refuse(report)
        else:
            refuse(report)


def test_capacity_sizes_e18_math():
    report = capacity.capacity_report(E18_MIX, B0_POOLS, tokens=E18_TOKENS, parent=(B0_MIX, 5188))
    rows = {row["pack"]: row for row in report}
    math_rows = [rows["finemath"], rows["pes2o"]]
    total = sum(row["drawn_before"] + row["draw"] for row in math_rows)
    assert sum(row["drawn_before"] for row in math_rows) == pytest.approx(12_750_029, abs=2)
    assert total == pytest.approx(19_496_141, abs=2)
    assert all(row["wraps"] and row["fill"] > 1 for row in math_rows)
    assert capacity.required_pool_tokens(total) == pytest.approx(21_445_755, abs=2)
    assert [row["required_tokens"] for row in math_rows] == [10_722_878] * 2
    with pytest.raises(ValueError, match="finemath: pool 8,250,133, needs 9,748,070"):
        capacity.refuse_wrapping(report)
    # code is not drawn through, but its pool is under the margin: short, no wrap
    assert not rows["code"]["wraps"] and rows["code"]["short"]
    assert rows["code"]["fill"] == pytest.approx(0.953, abs=5e-4) and rows["code"]["required_tokens"] == 17_323_131
    with pytest.raises(ValueError) as refused:
        capacity.refuse_wrapping(report)
    assert "code:" not in str(refused.value)
    # the parent's draws count: without them math would seem to fit
    alone = capacity.capacity_report(E18_MIX, B0_POOLS, tokens=E18_TOKENS)
    assert not any(row["wraps"] for row in alone)


def test_pack_draws_follows_the_sampler(tmp_path, tiny_tokenizer):
    """The same lanes and pack shares as ``MixtureSampler``: by the mix's weights, else by pool token counts."""
    shards = []
    for name, lane, docs in [("a", "english", 30), ("b", "english", 10), ("m", "math", 5), ("n", "math", 5),
                             ("z", "math", 5), ("idle", "other", 5)]:
        texts = [(f"{name}-{i}", "the quick brown fox jumps over the lazy dog") for i in range(docs)]
        shards.append(write_shard(texts, tiny_tokenizer, tmp_path / name, pack_id=name, lane=lane, split="train",
                                  source_id=name, lang=None))
    path = tmp_path / "mix.yaml"
    path.write_text("name: t\nlanes: {english: 0.7, math: 0.3, other: 0}\npacks:\n  math: {m: 3, n: 1, z: 0}\n",
                    encoding="utf-8")
    mix = load_mix(path)
    pool, lane_of = {s.pack_id: s.token_count for s in shards}, {s.pack_id: s.lane for s in shards}
    targets = MixtureSampler(shards, mix, seed=1, rows=2, seq_len=8, bos_id=0, eos_id=0).summary()["lane_pack_targets"]
    expected = dict.fromkeys(pool, 0.0) | {pack: mix.lanes[lane] * share * 1_000
                                           for lane, packs in targets.items() for pack, share in packs.items()}
    assert capacity.pack_draws(mix, pool, lane_of, 1_000) == pytest.approx(expected)
    assert expected["a"] == pytest.approx(525) and expected["m"] == pytest.approx(225) and expected["z"] == 0


@pytest.mark.filterwarnings("ignore:pack a. all 7 documents handed out:RuntimeWarning")
def test_served_tokens_is_what_a_pack_has_handed_out(tmp_path, tiny_tokenizer):
    texts = [(f"d{i}", "the quick brown fox " * (i + 1)) for i in range(7)]
    info = write_shard(texts, tiny_tokenizer, tmp_path / "a", pack_id="a", lane="x", split="train", source_id="a",
                       lang=None)
    eos = Tokenizer.from_file(str(tiny_tokenizer)).token_to_id("<|endoftext|>")
    stream = PackStream("a", [info], seed=1, eos_id=eos)
    for _ in range(12):  # past one epoch
        assert capacity.served_tokens(stream) == stream.tokens_served
        stream.next_doc()
    assert capacity.served_tokens(stream) == stream.tokens_served > info.token_count


@pytest.mark.parametrize(("text", "says"), [
    ("name: t\nlanes: {english: 0.5, poetry: 0.5}\n", "lane poetry has weight 0.5 but no train shards"),
    ("name: t\nlanes: {math_stem: 1.0}\npacks:\n  math_stem: {finemath: 1}\n", r"not in the mix \['pes2o'\]"),
    ("name: t\nlanes: {math_stem: 1.0}\npacks:\n  math_stem: {finemath: 1, pes2o: 1, x: 1}\n",
     r"not in the shards \['x'\]"),
], ids=["no shards", "unlisted pack", "unknown pack"])
def test_pack_draws_refuses_what_the_sampler_refuses(tmp_path, text, says):
    path = tmp_path / "mix.yaml"
    path.write_text(text, encoding="utf-8")
    pool, lane_of = b0_train()
    with pytest.raises(ValueError, match=says):
        capacity.pack_draws(load_mix(path), pool, lane_of, 100)


def e18_argv(out) -> list[str]:
    return ["--mix", str(E18_MIX), "--pools", str(B0_POOLS), "--tokens", str(E18_TOKENS), "--parent-mix", str(B0_MIX),
            "--parent-steps", "5188", "--margin", "1.1", "--out", str(out)]


def test_cli_exits_1_on_a_wrap_and_0_otherwise(tmp_path, capsys):
    out = tmp_path / "e18.json"
    assert capacity.main(e18_argv(out)) == 1
    printed = capsys.readouterr().out
    assert "fill 1.182, WRAPS" in printed and "fill 0.953, SHORT of the supply margin" in printed
    assert "under the supply margin: finemath" in printed
    assert "finemath: pool 8,250,133, needs 9,748,070" in printed
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["tag"] == "estimate"
    assert record["command"].startswith("python -m bda.proxy.capacity --mix ")
    assert record["lanes"]["math_stem"]["required_tokens"] == 21_445_755
    assert capacity.main(["--mix", str(B0_MIX), "--pools", str(B0_POOLS), "--tokens", str(B0_TOKENS)]) == 0


@pytest.mark.parametrize("extra", [["--parent-mix", str(B0_MIX)], ["--parent-steps", "5188"]], ids=["mix", "steps"])
def test_cli_needs_both_parent_arguments(extra):
    with pytest.raises(SystemExit) as stopped:
        capacity.main(["--mix", str(E18_MIX), "--pools", str(B0_POOLS), "--tokens", "100", *extra])
    assert stopped.value.code == 2


def test_committed_e18_sizing_is_what_the_command_writes(tmp_path):
    committed = json.loads(E18_JSON.read_text(encoding="utf-8"))
    out = tmp_path / "e18.json"
    capacity.main(e18_argv(out))
    fresh = json.loads(out.read_text(encoding="utf-8"))
    assert committed["command"].endswith("--out experiments/M4/capacity_e18.json")
    for record in (committed, fresh):
        del record["command"], record["setup"]["date"]
    assert committed == fresh


# ------------------------------------------------------------------------------------- max_epochs, and no other repeat
def lane_shards(tmp_path, tokenizer):
    """Two piece lanes and the exact lane ``indic``, packs of different sizes."""
    shards = []
    for name, lane, docs in [("a", "code", 23), ("b", "code", 9), ("e", "english", 41), ("c", "indic", 7),
                             ("d", "indic", 11)]:
        texts = [(f"{name}-{i}", "the quick brown fox " * (i % 5 + 1)) for i in range(docs)]
        shards.append(write_shard(texts, tokenizer, tmp_path / name, pack_id=name, lane=lane, split="train",
                                  source_id=name, lang=None))
    return shards


LANES = ("name: t\nlanes: {code: 0.35, english: 0.5, indic: 0.15}\nexact_lane: indic\n"
         "packs:\n  code: {a: 3, b: 1}\n  indic: {c: 1, d: 1}\n")


@pytest.mark.parametrize(("epochs", "rows", "seq_len"), [(1, 1, 1), (1, 2, 8), (3, 1, 1), (3, 2, 8)])
def test_a_run_the_guard_passes_repeats_no_more_than_max_epochs(tmp_path, tiny_tokenizer, epochs, rows, seq_len):
    """Filled to within a token (and the rounding to whole steps) of ``max_epochs`` x the pool: no further epoch."""
    shards = lane_shards(tmp_path, tiny_tokenizer)
    eos = Tokenizer.from_file(str(tiny_tokenizer)).token_to_id("<|endoftext|>")
    path = tmp_path / "mix.yaml"
    path.write_text(LANES + f"max_epochs: {epochs}\n", encoding="utf-8")
    mix = load_mix(path)
    pool, lane_of = {s.pack_id: s.token_count for s in shards}, {s.pack_id: s.lane for s in shards}
    per_token = capacity.pack_draws(mix, pool, lane_of, 1)
    n = rows * seq_len
    steps = min(math.floor((epochs * pool[k] - 1) / per_token[k] / n) for k in pool)
    for seed in (1, 2, 3):
        sampler = MixtureSampler(shards, mix, seed=seed, rows=rows, seq_len=seq_len, bos_id=eos, eos_id=eos)
        assert capacity.check_run(sampler, steps * n) is not None
        with pytest.raises(ValueError, match="would wrap"):
            capacity.check_run(sampler, (steps + 1) * n + math.ceil(1 / min(per_token.values())))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if epochs > 1 else "error", RuntimeWarning)  # the sampler's, at a wrap
            for _ in range(steps):
                batch = sampler.next_batch()
        assert max(batch.pack_epochs.values()) == epochs - 1


def test_max_epochs_allows_that_many_and_still_refuses_a_pool_sized_wrong(tmp_path):
    mix_path, pools_path = arm_files(tmp_path, 5_000_000)  # e6.x draws 9,999,155: 2 epochs of its pool
    mix_path.write_text(mix_path.read_text(encoding="utf-8") + "max_epochs: 2\n", encoding="utf-8")
    report = capacity.capacity_report(mix_path, pools_path, tokens=B0_TOKENS)
    row = {row["pack"]: row for row in report}["e6.x"]
    assert not row["wraps"] and row["short"] and row["fill"] == pytest.approx(1.9998, abs=1e-4)
    assert row["required_tokens"] == 5_499_536  # half of what one epoch would need
    capacity.refuse_wrapping(report)
    wrong_mix, wrong_pools = arm_files(tmp_path, 4_000_000)
    wrong_mix.write_text(wrong_mix.read_text(encoding="utf-8") + "max_epochs: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"would wrap: e6\.x: pool 4,000,000"):
        capacity.refuse_wrapping(capacity.capacity_report(wrong_mix, wrong_pools, tokens=B0_TOKENS))


def test_rows_of_one_pack_add_up(tmp_path):
    pools = tmp_path / "pools.json"
    rows = [{"split": "train", "name": "x", "lane": "english", "tokens": 100},
            {"split": "train", "name": "x", "lane": "english", "tokens": 40},
            {"split": "eval", "name": "x", "lane": "english", "tokens": 7}]
    pools.write_text(json.dumps({"shards": rows}), encoding="utf-8")
    assert capacity._train_packs(pools) == ({"x": 140}, {"x": "english"})
    pools.write_text(json.dumps({"shards": [*rows, rows[0] | {"lane": "code"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="pack x has shards in two lanes"):
        capacity._train_packs(pools)

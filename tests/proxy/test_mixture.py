# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/tests/test_mixture.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: bda-shard-v1 fixture shards and tokenizer, lanes from a mix file, tests for pack cursors and saved state.
import json
import random
import warnings
from collections import Counter
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import yaml

from bda.proxy.mixture import (
    LaneStream,
    MixtureSampler,
    PackStream,
    fast_forward,
    load_mix,
    split_into_pieces,
)
from bda.proxy.pools import indic_shares
from bda.proxy.shards import discover_shards, open_shard, write_shard

# the tiny fixture packs wrap often; the tests of the warning itself catch it
pytestmark = pytest.mark.filterwarnings("ignore:pack .* so documents repeat:RuntimeWarning")
REPO = Path(__file__).resolve().parents[2]
PACKS = {  # pack -> (lane, documents)
    "en-a": ("english", 90), "en-b": ("english", 30), "code-a": ("code", 80), "finemath": ("math_stem", 60),
    "pes2o": ("math_stem", 60), "fineweb-2.hi": ("indic", 80), "fineweb-2.bn": ("indic", 40),
}
B0 = {"english": 0.55, "code": 0.15, "math_stem": 0.15, "indic": 0.15}
OTHER = {"english": 0.30, "code": 0.30, "math_stem": 0.25, "indic": 0.15}
PIECE_LANES = ("english", "code", "math_stem")
_WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "again", "def", "return", "x", "3.14", "{",
          "}", "(", ")", ":", ",", ".", "আমি", "বাংলায়", "গান", "গাই", "কথা", "বলি", "नमस्ते", "दुनिया"]


@pytest.fixture(scope="module")
def shard_root(tiny_tokenizer, tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mix_shards")
    rng = random.Random(1)
    for pack, (lane, n_docs) in PACKS.items():
        docs = [(f"{pack}-{i}", f"{pack} {i}: " + " ".join(rng.choices(_WORDS, k=rng.randint(3, 90))))
                for i in range(n_docs)]
        write_shard(docs, tiny_tokenizer, root / pack, pack_id=pack, lane=lane, split="train", source_id=pack,
                    lang=None)
    return root


@pytest.fixture(scope="module")
def shards(shard_root):
    sha = json.loads((shard_root / "en-a.json").read_text())["tokenizer_sha256"]
    return discover_shards(shard_root, "train", sha)


@pytest.fixture(scope="module")
def eos(shard_root) -> int:
    return json.loads((shard_root / "en-a.json").read_text())["eos_id"]


@pytest.fixture
def mix(tmp_path):
    def make(lanes=B0, *, name="m", exact_lane="indic", packs=None, **extra):
        path = tmp_path / f"{name}.yaml"
        data = {"name": name, "lanes": lanes, "exact_lane": exact_lane, "packs": packs or {}, **extra}
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_mix(path)
    return make


@pytest.fixture
def make_sampler(shards, mix, eos):
    def make(weights=None, *, seed=1, rows=4, seq_len=128, pool=None, start_cursors=None):
        return MixtureSampler(shards if pool is None else pool, weights or mix(), seed=seed, rows=rows, seq_len=seq_len,
                              bos_id=eos, eos_id=eos, start_cursors=start_cursors)
    return make


def same(a, b):
    return (np.array_equal(a.inputs, b.inputs) and np.array_equal(a.targets, b.targets)
            and np.array_equal(a.seg, b.seg) and a.lane_tokens == b.lane_tokens and a.pack_tokens == b.pack_tokens)


def documents(shards) -> dict[str, list[str]]:
    """Each pack's documents, one character per token."""
    out = {}
    for info in shards:
        tokens, offsets = open_shard(info)
        out[info.pack_id] = ["".join(map(chr, tokens[a:b])) for a, b in pairwise(offsets)]
    return out


# ------------------------------------------------------------------------------------------------------------ the mix file
def test_committed_b0_mix_matches_the_plan_and_e4_shares():
    b0 = load_mix(REPO / "experiments/B0/mix.yaml")
    assert b0.name == "B0" and b0.lanes == B0 and b0.exact_lane == "indic"
    assert b0.packs["math_stem"] == {"finemath": 0.5, "pes2o": 0.5}
    shares = indic_shares(REPO / "experiments/E4/results/manifests/alpha0.3.corpus_manifest.json")
    assert b0.packs["indic"] == {f"fineweb-2.{lang}": share for lang, share in shares.items()}


def test_weights_must_sum_to_one(mix):
    with pytest.raises(ValueError, match="sum to"):
        mix({"english": 0.5, "indic": 0.4})
    with pytest.raises(ValueError, match="sum to"):
        mix({"english": 0.85 + 1e-8, "indic": 0.15})
    with pytest.raises(ValueError, match="negative"):
        mix({"english": 1.2, "code": -0.2}, exact_lane=None)
    with pytest.raises(ValueError, match="exact_lane"):
        mix(exact_lane="indik")
    with pytest.raises(ValueError, match="unknown key"):
        mix(exact_lanes="indic")
    with pytest.raises(ValueError, match="packs"):
        mix(packs={"indik": {"a": 1}})
    with pytest.raises(ValueError, match="packs"):
        mix(packs={"indic": {"fineweb-2.hi": -1, "fineweb-2.bn": 2}})


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2", None])
def test_max_epochs_is_a_count_of_1_or_more(mix, bad):
    assert mix().max_epochs == 1 and mix(max_epochs=16).max_epochs == 16
    with pytest.raises(ValueError, match="max_epochs"):
        mix(max_epochs=bad)


def test_missing_pack_refused(make_sampler, mix, shards):
    with pytest.raises(ValueError, match="pes2o"):  # named by the mix, not in the shards
        make_sampler(pool=[s for s in shards if s.pack_id != "pes2o"],
                     weights=mix(packs={"math_stem": {"finemath": 0.5, "pes2o": 0.5}}))
    with pytest.raises(ValueError, match="pes2o"):  # in the shards, left out of the mix's list
        make_sampler(weights=mix(packs={"math_stem": {"finemath": 1.0}}))
    with pytest.raises(ValueError, match="code"):  # a weighted lane without shards
        make_sampler(pool=[s for s in shards if s.lane != "code"])


def test_eval_shards_refused(tiny_tokenizer, tmp_path, make_sampler, shards):
    held = write_shard([("d", "held out text")], tiny_tokenizer, tmp_path / "held", pack_id="held", lane="english",
                       split="eval", source_id="s", lang=None)
    with pytest.raises(ValueError, match="train"):
        make_sampler(pool=[*shards, held])


def test_wrong_eos_id_refused(shards, mix, eos):
    sampler = MixtureSampler(shards, mix(), seed=1, rows=2, seq_len=64, bos_id=eos, eos_id=eos - 1)
    with pytest.raises(ValueError, match="eos"):
        sampler.next_batch()


# --------------------------------------------------------------------------------------------------------------- shares
def test_exact_lane_every_batch(make_sampler):
    sampler = make_sampler(rows=16, seq_len=1024)
    total = 0
    for t in range(1, 201):
        batch = sampler.next_batch()
        assert batch.targets.shape == (16, 1024) == batch.inputs.shape == batch.seg.shape
        assert batch.targets.dtype == batch.inputs.dtype == batch.seg.dtype == np.int64
        assert sum(batch.lane_tokens.values()) == sum(batch.pack_tokens.values()) == 16_384
        assert batch.lane_tokens["indic"] in (2457, 2458)
        total += batch.lane_tokens["indic"]
        assert total == 15 * 16_384 * t // 100


@pytest.mark.parametrize("seq_len", [1024, 64, 32])
def test_piece_lanes_delivery_bounds(make_sampler, seq_len):
    """With k piece lanes and pieces of L tokens, at every step: 0 <= taken - target < L, and
    -(k-1) L < delivered - target < L (proof in bda.proxy.mixture)."""
    sampler = make_sampler(rows=16, seq_len=seq_len)
    n, k, delivered = 16 * seq_len, len(PIECE_LANES), Counter()
    for t in range(1, 201):
        delivered.update(sampler.next_batch().lane_tokens)
        for lane in PIECE_LANES:
            ls, target = sampler.lanes[lane], Fraction(str(B0[lane])) * n * t
            assert ls.taken - delivered[lane] == sum(len(p.tokens) for p in ls.ready), (lane, t)
            assert 0 <= ls.taken - target < seq_len, (lane, t)
            assert -(k - 1) * seq_len < delivered[lane] - target < seq_len, (lane, t)


def test_lane_shares_when_the_exact_lane_is_unnamed(make_sampler, mix):
    sampler = make_sampler(mix(exact_lane=None), rows=8, seq_len=256)
    delivered = Counter()
    for _ in range(100):
        delivered.update(sampler.next_batch().lane_tokens)
    for lane, share in B0.items():
        assert delivered[lane] / (100 * 2048) == pytest.approx(share, abs=0.005)


def test_pack_weights_inside_a_lane(make_sampler, mix):
    by_tokens = make_sampler(rows=8, seq_len=512)
    weighted = make_sampler(mix(name="w", packs={"english": {"en-a": 1, "en-b": 3},
                                                 "indic": {"fineweb-2.hi": 0, "fineweb-2.bn": 1}}), rows=8, seq_len=512)
    got, default = Counter(), Counter()
    for _ in range(150):
        got.update(weighted.next_batch().pack_tokens)
        default.update(by_tokens.next_batch().pack_tokens)
    assert got["en-b"] / (got["en-a"] + got["en-b"]) == pytest.approx(0.75, abs=0.02)
    assert got["fineweb-2.hi"] == 0 and got["fineweb-2.bn"] > 0
    count = {pack: stream.token_count for pack, stream in by_tokens.packs.items()}
    assert default["en-a"] / (default["en-a"] + default["en-b"]) == pytest.approx(
        count["en-a"] / (count["en-a"] + count["en-b"]), abs=0.02)


def test_pack_shares_in_the_exact_lane(make_sampler, mix):
    sampler = make_sampler(mix(packs={"indic": {"fineweb-2.hi": 1, "fineweb-2.bn": 3}}), rows=16, seq_len=1024)
    got = Counter()
    for _ in range(150):
        batch = sampler.next_batch()
        got.update(batch.pack_tokens)
        assert batch.pack_tokens.get("fineweb-2.hi", 0) + batch.pack_tokens.get("fineweb-2.bn", 0) in (2457, 2458)
    assert got["fineweb-2.bn"] / (got["fineweb-2.hi"] + got["fineweb-2.bn"]) == pytest.approx(0.75, abs=0.01)


# ---------------------------------------------------------------------------------------------- determinism and order
def test_same_seed_same_batches(make_sampler):
    a, b = make_sampler(seed=5), make_sampler(seed=5)
    for _ in range(20):
        x, y = a.next_batch(), b.next_batch()
        assert same(x, y) and x.state == y.state


def test_other_seed_other_batches(make_sampler):
    a, b = make_sampler(seed=5), make_sampler(seed=6)
    assert not np.array_equal(a.next_batch().targets, b.next_batch().targets)


def test_without_replacement_within_epoch_then_new_epoch(shards):
    infos = [s for s in shards if s.pack_id == "finemath"]
    stream = PackStream("finemath", infos, seed=3, eos_id=open_shard(infos[0])[0][-1])
    docs = set(documents(infos)["finemath"])
    first = ["".join(map(chr, stream.next_doc())) for _ in docs]
    assert stream.cursor() == (0, len(docs)) and set(first) == docs
    second = ["".join(map(chr, stream.next_doc())) for _ in docs]
    assert stream.cursor() == (1, len(docs)) and set(second) == docs and second != first


def test_first_wrap_of_a_pack_warns_once(shards):
    infos = [s for s in shards if s.pack_id == "finemath"]
    stream = PackStream("finemath", infos, seed=3, eos_id=open_shard(infos[0])[0][-1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(stream.n_docs):
            stream.next_doc()
    with pytest.warns(RuntimeWarning, match="finemath.*epoch 1"):
        stream.next_doc()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2 * stream.n_docs):  # past two more wraps
            stream.next_doc()
    assert stream.epoch == 3


def test_summary_has_the_pack_epochs(make_sampler):
    sampler = make_sampler(rows=16, seq_len=256)
    assert sampler.summary()["pack_epochs"] == dict.fromkeys(PACKS, 0)
    with pytest.warns(RuntimeWarning, match="documents repeat"):
        batches = [sampler.next_batch() for _ in range(20)]
    epochs = sampler.summary()["pack_epochs"]
    assert epochs == batches[-1].pack_epochs and set(epochs) == set(PACKS) and max(epochs.values()) > 0


def record_docs(sampler) -> dict[str, list[bytes]]:
    """Every document each pack of ``sampler`` hands out from now on."""
    seen = {pack: [] for pack in sampler.packs}

    def recording(real, log):
        def next_doc():
            doc = real()
            log.append(doc.tobytes())
            return doc
        return next_doc

    for pack, stream in sampler.packs.items():
        stream.next_doc = recording(stream.next_doc, seen[pack])
    return seen


def test_pack_order_independent_of_mix(make_sampler, mix):
    a, b = make_sampler(mix(B0, name="a")), make_sampler(mix(OTHER, name="b"))
    seen_a, seen_b = record_docs(a), record_docs(b)
    for _ in range(200):
        a.next_batch()
        b.next_batch()
    for pack in PACKS:
        common = min(len(seen_a[pack]), len(seen_b[pack]))
        assert common > 20 and seen_a[pack][:common] == seen_b[pack][:common], pack


def test_start_cursors_continue_pack_order(make_sampler, mix):
    a = make_sampler()
    fast_forward(a, 50)
    cursors = a.pack_cursors()
    b = make_sampler(mix(OTHER, name="b"), start_cursors=cursors)
    assert b.pack_cursors() == cursors
    for pack in PACKS:  # 100 documents: every pack goes past the end of an epoch
        for _ in range(100):
            assert np.array_equal(a.packs[pack].next_doc(), b.packs[pack].next_doc()), pack


def test_cursors_of_packs_not_used_are_kept(make_sampler):
    cursors = {"en-a": (2, 7), "gone": (1, 3)}
    sampler = make_sampler(start_cursors=cursors)
    assert sampler.pack_cursors()["gone"] == (1, 3) and sampler.pack_cursors()["en-a"] == (2, 7)
    assert sampler.pack_cursors()["en-b"] == (0, 0)
    with pytest.raises(ValueError, match="cursor"):
        make_sampler(start_cursors={"en-a": (0, 91)})


# ------------------------------------------------------------------------------------------- saved state and resume
def saved(state) -> dict:
    return json.loads(json.dumps(state))


def test_resume_from_saved_state_yields_the_next_batch(make_sampler):
    """P13: the state is that of the last CONSUMED batch, even when batches were built ahead of it."""
    uninterrupted = make_sampler(seed=3)
    batches = [uninterrupted.next_batch() for _ in range(34)]  # 30 consumed, 4 prefetched
    state = saved(batches[29].state)
    assert state == batches[29].state  # it round-trips through JSON unchanged
    assert state["step"] == 30 and uninterrupted.state_dict()["step"] == 34
    resumed = make_sampler(seed=3)
    resumed.load_state_dict(state)
    assert resumed.state_dict() == state
    for expected in batches[30:]:
        got = resumed.next_batch()
        assert same(got, expected) and got.state == expected.state


def test_resume_of_a_branched_sampler(make_sampler, mix):
    parent = make_sampler()
    fast_forward(parent, 25)
    branch_mix = mix(OTHER, name="b")
    branch = make_sampler(branch_mix, start_cursors=parent.pack_cursors())
    batches = [branch.next_batch() for _ in range(12)]
    resumed = make_sampler(branch_mix)
    resumed.load_state_dict(saved(batches[9].state))
    assert same(resumed.next_batch(), batches[10]) and same(resumed.next_batch(), batches[11])


def test_state_refused_by_another_run(make_sampler, mix):
    state = saved(make_sampler(seed=3).next_batch().state)
    for other in (make_sampler(seed=4), make_sampler(mix(OTHER, name="b"), seed=3),
                  make_sampler(seed=3, rows=2)):
        with pytest.raises(ValueError, match="saved state"):
            other.load_state_dict(state)
    used = make_sampler(seed=3)
    used.next_batch()
    with pytest.raises(ValueError, match="already"):
        used.load_state_dict(state)
    wrong = dict(state, pack_cursors=dict(state["pack_cursors"], **{"en-a": [5, 0]}))
    with pytest.raises(ValueError, match="does not end"):
        make_sampler(seed=3).load_state_dict(wrong)


def test_summary_counts_pending_tokens(make_sampler):
    sampler = make_sampler()
    delivered = 0
    for _ in range(10):
        delivered += sampler.next_batch().targets.size
    summary = json.loads(json.dumps(sampler.summary()))
    taken = sum(summary["lane_tokens_taken"].values()) + summary["exact_lane"]["tokens"]
    served = sum(pack["tokens_served"] for pack in summary["packs"].values())
    assert summary["steps"] == 10 and summary["pending_tokens"] == served - delivered > 0
    assert taken <= served and set(summary["packs"]) == set(PACKS)


# ------------------------------------------------------------------------------------------------ pieces and segments
def test_pieces_are_cut_at_fixed_offsets_from_the_document_start():
    doc = np.arange(1, 251, dtype=np.uint16)
    pieces = split_into_pieces(doc, 100, 999, "p", "code")
    assert [len(p.tokens) for p in pieces] == [100, 100, 50]
    assert [p.prev for p in pieces] == [999, 100, 200]  # BOS, then the previous token of the document
    assert np.array_equal(np.concatenate([p.tokens for p in pieces]), doc)


def test_lane_stream_takes_whole_pieces_of_whole_documents(shards, eos):
    infos = [s for s in shards if s.pack_id == "code-a"]
    lane = LaneStream("code", {"code-a": PackStream("code-a", infos, 1, eos)}, {"code-a": 1.0}, eos, 32)
    for target in (50, 77, 300, 313, 1000, 1007, 2500):
        lane.take_until(target)
        assert 0 <= lane.taken - target < 32
    assert all(len(p.tokens) == 32 or p.tokens[-1] == eos for p in lane.ready)


def test_segments_never_cross_documents(make_sampler, shards, eos):
    docs = documents(shards)
    everything = [doc for pack in docs.values() for doc in pack]
    assert all(doc.count(chr(eos)) == 1 and doc.endswith(chr(eos)) for doc in everything)
    sampler = make_sampler(rows=4, seq_len=128)
    continued = started = 0
    for _ in range(40):
        batch = sampler.next_batch()
        inputs, targets, seg = (x.reshape(-1) for x in (batch.inputs, batch.targets, batch.seg))
        start = np.r_[True, seg[1:] != seg[:-1]]
        starts = np.flatnonzero(start)
        assert all(row * 128 in starts for row in range(4))
        assert np.array_equal(np.diff(seg)[starts[1:] - 1], np.ones(len(starts) - 1)) and seg[0] == 0
        assert np.array_equal(inputs[1:][~start[1:]], targets[:-1][~start[1:]])
        for a, b in zip(starts, [*starts[1:], len(targets)], strict=True):
            text = "".join(map(chr, targets[a:b]))
            assert chr(eos) not in text[:-1]
            if inputs[a] == eos:  # BOS: the segment opens a document
                assert any(doc.startswith(text) for doc in everything)
                started += 1
            else:  # a continuation: one real token of context, then more of the same document
                assert any(chr(inputs[a]) + text in doc for doc in everything)
                continued += 1
        assert batch.docs_started == int((inputs[starts] == eos).sum())
    assert continued > 20 and started > 20


def test_packs_the_mix_does_not_read_do_not_change_the_batches(make_sampler, shards, mix, tiny_tokenizer, tmp_path):
    """Why runs on datasets that differ only in unread packs are one arm (ruling R-M4-19)."""
    sha = shards[0].tokenizer_sha256
    write_shard([(f"u{i}", "quick brown fox " * 5) for i in range(20)], tiny_tokenizer, tmp_path / "unread",
                pack_id="unread", lane="e6.other", split="train", source_id="unread", lang=None)
    more = [*shards, *discover_shards(tmp_path, "train", sha)]
    assert len(more) == len(shards) + 1
    alone, beside = make_sampler(), make_sampler(pool=more)
    for _ in range(20):
        assert same(alone.next_batch(), beside.next_batch())

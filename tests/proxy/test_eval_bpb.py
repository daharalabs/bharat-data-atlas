"""bpb scoring of the eval slices: windows, sums, files and the eval CLI."""
import hashlib
import json
import math
import random
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from bda.proxy import analyze, eval_bpb, train
from bda.proxy.model import ModelConfig, ProxyLM
from bda.proxy.shards import open_shard, write_shard
from bda.tokenizer.train_bpe import save, train_raw

pytestmark = pytest.mark.filterwarnings("ignore:pack .* so documents repeat:RuntimeWarning")

VOCAB = 300
TINY = ["--n-layer", "1", "--d-model", "32", "--n-head", "4", "--ffn-hidden", "64"]
_WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "def", "return", "x", "3.14", "{", "}",
          "আমি", "বাংলায়", "গান", "গাই", "नमस्ते", "दुनिया"]
_TEXT = ["the quick brown fox jumps over the lazy dog, again and again", "আমি বাংলায় গান গাই। আমি বাংলায় কথা বলি।",
         "def f(x):\n    return {'a': x[0] >= 3.14}", "नमस्ते दुनिया 😀 🇮🇳"]
SLICES = {"en_global": "english", "indic.hi": "indic", "indic.bn": "indic", "agentic_json": "agentic"}
TRAIN_PACKS = {"en-a": "english", "code-a": "code", "fineweb-2.hi": "indic"}
MIX = "name: B0\nlanes: {english: 0.5, code: 0.35, indic: 0.15}\nexact_lane: indic\n"


def _docs(name, n, rng, words=(3, 40)):
    return [(f"{name}-{i}", f"{name} {i}: " + " ".join(rng.choices(_WORDS, k=rng.randint(*words)))) for i in range(n)]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("eval_env")
    tokenizer = train_raw(_TEXT * 20, 298, 2)
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    tok = save(tokenizer, d / "tokenizer.json")
    rng = random.Random(1)
    for name, lane in SLICES.items():
        write_shard(_docs(name, 5, rng), tok, d / "eval" / name, pack_id=name, lane=lane, split="eval",
                    source_id=name, lang=None, slice_name=name)
    write_shard(_docs("long", 1, rng, words=(300, 300)), tok, d / "long" / "long", pack_id="long", lane="english",
                split="eval", source_id="long", lang=None, slice_name="long")
    for name, lane in TRAIN_PACKS.items():
        write_shard(_docs(name, 200, rng), tok, d / "train" / name, pack_id=name, lane=lane, split="train",
                    source_id=name, lang=None)
    (d / "B0.yaml").write_text(MIX)
    return d


def shards(env, folder="eval"):
    return eval_bpb.eval_shards(env / folder, train._load_tokenizer(str(env / "tokenizer.json"))[0])


def bos(env):
    return train._load_tokenizer(str(env / "tokenizer.json"))[2]


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return ProxyLM(ModelConfig(vocab_size=VOCAB, n_layer=1, d_model=32, n_head=4, ffn_hidden=64, init_std=0.1))


def score(env, model, out, folder="eval", seq_len=16):
    return eval_bpb.score_slices(model, shards(env, folder), seq_len=seq_len, bos_id=bos(env), device="cpu",
                                 precision="fp32", out_dir=out)


# ------------------------------------------------------------------------------------------------------------ windows
def _scored(targets):
    return targets[targets != -100]


def test_windows_context_and_no_eos():
    eos = 0
    text = np.arange(1, 2501)
    windows = eval_bpb.doc_windows(np.append(text, eos), 1024, eos)
    assert [len(targets) for _, targets in windows] == [1024, 1024, 1024, 964]
    assert [len(_scored(targets)) for _, targets in windows] == [1024, 512, 512, 452]
    assert all(len(inputs) == len(targets) for inputs, targets in windows)
    assert windows[0][0][0] == eos  # BOS
    assert windows[1][0][0] == text[511]  # the one token before the window
    for k, (inputs, targets) in enumerate(windows):
        assert np.array_equal(inputs, np.concatenate([[eos if k == 0 else text[k * 512 - 1]],
                                                      text[k * 512:k * 512 + len(targets) - 1]]))
        assert k == 0 or (targets[:512] == -100).all()  # a later window scores only its last half


@pytest.mark.parametrize("n", [1, 15, 16, 17, 24, 25, 3 * 16 + 7])
def test_every_token_is_scored_exactly_once_with_its_left_context(n):
    seq_len, eos = 16, 0
    text = np.arange(1, n + 1)  # a token's id is its place in the document
    windows = eval_bpb.doc_windows(np.append(text, eos), seq_len, eos)
    assert np.array_equal(np.concatenate([_scored(t) for _, t in windows]), text)  # once each, in order, no EOS
    for inputs, targets in windows:
        for j in np.flatnonzero(targets != -100):
            if targets[j] > seq_len:  # past the first window
                assert j + 1 >= seq_len // 2  # inputs[:j + 1] is what the token is predicted from


@pytest.mark.parametrize(("n", "lengths", "scored"), [
    (1024 + 1, [1024, 513], [1024, 1]),
    (3 * 1024 + 7, [1024, 1024, 1024, 1024, 1024, 519], [1024, 512, 512, 512, 512, 7]),
])
def test_windows_just_past_one_and_three_contexts(n, lengths, scored):
    text = np.arange(1, n + 1)
    windows = eval_bpb.doc_windows(np.append(text, 0), 1024, 0)
    assert [len(t) for _, t in windows] == lengths
    assert [len(_scored(t)) for _, t in windows] == scored
    assert np.array_equal(np.concatenate([_scored(t) for _, t in windows]), text)


def test_stride_does_not_matter_for_a_document_of_one_window():
    model, seq_len = tiny_model(), 16
    rng = np.random.default_rng(0)
    for n in (1, 7, seq_len):
        document = np.append(rng.integers(1, VOCAB, n), 0)
        half, one = (eval_bpb.score_windows(model, eval_bpb.doc_windows(document, seq_len, 0, stride), "cpu", "fp32")
                     for stride in (seq_len // 2, 1))
        assert np.array_equal(half, one)


def test_doc_windows_refuses_a_document_without_eos_or_a_bad_stride():
    with pytest.raises(ValueError, match="does not end in"):
        eval_bpb.doc_windows(np.arange(1, 10), 4, 0)
    for stride in (0, 5):
        with pytest.raises(ValueError, match="stride"):
            eval_bpb.doc_windows(np.array([1, 0]), 4, 0, stride)


# ------------------------------------------------------------------------------------------------------------ scoring
def test_bpb_uniform_model(env, tmp_path):
    model = tiny_model()
    with torch.no_grad():
        model.embed.weight.zero_()  # the head is tied: every logit is 0
    docs = score(env, model, tmp_path)
    found = shards(env)
    n_tokens = np.concatenate([np.diff(open_shard(s)[1]) for s in found])
    n_bytes = pd.concat(pd.read_parquet(f"{s.stem}.docs.parquet") for s in found)["n_bytes"].to_numpy()
    assert list(docs.columns) == ["slice", "doc_id", "bits", "bytes", "tokens"]
    assert np.array_equal(docs["tokens"], n_tokens - 1)
    assert np.array_equal(docs["bytes"], n_bytes)
    assert docs["bits"].to_numpy() == pytest.approx((n_tokens - 1) * math.log2(VOCAB), rel=1e-6)
    table = pd.read_csv(tmp_path / "slices.csv").set_index("slice")
    part = docs[docs["slice"] == "en_global"]
    assert table.loc["en_global", "bpb"] == pytest.approx(part["bits"].sum() / part["bytes"].sum(), rel=1e-12)


def test_long_document_equals_sum_over_scored_spans(env, tmp_path):
    model, seq_len, start = tiny_model(), 16, bos(env)
    docs = score(env, model, tmp_path, folder="long", seq_len=seq_len)
    tokens, offsets = open_shard(shards(env, "long")[0])
    text = [int(t) for t in tokens[offsets[0]:offsets[1] - 1]]
    assert len(text) > 10 * seq_len
    stride, nats, scored, begin = seq_len // 2, 0.0, [], 0
    while len(scored) < len(text):
        window = text[begin:begin + seq_len]
        inputs = [start if begin == 0 else text[begin - 1], *window[:-1]]
        nll = model.eval().token_nll(torch.tensor([inputs]), torch.tensor([window]))[0]
        new = range(len(scored) - begin, len(window))  # the positions no earlier window scored
        nats += sum(float(nll[j]) for j in new)
        scored += [begin + j for j in new]
        begin += stride
    assert scored == list(range(len(text)))
    assert len(text) == docs["tokens"].iloc[0]
    assert docs["bits"].iloc[0] == pytest.approx(nats / math.log(2), rel=1e-6)


def test_score_slices_writes_the_groups(env, tmp_path):
    docs = score(env, tiny_model(), tmp_path)
    table = pd.read_csv(tmp_path / "slices.csv")
    assert list(table.columns) == ["slice", "bpb", "docs", "tokens", "bytes"]
    assert list(table["slice"]) == ["agentic_json", "en_global", "indic.bn", "indic.hi", "indic_mean", "pooled"]
    table = table.set_index("slice")
    assert table.loc["indic_mean", "bpb"] == pytest.approx(table.loc[["indic.bn", "indic.hi"], "bpb"].mean())
    assert table.loc["indic_mean", "docs"] == 10
    assert table.loc["pooled", "bpb"] == pytest.approx(docs["bits"].sum() / docs["bytes"].sum())
    saved = pd.read_csv(tmp_path / "docs.csv.gz", dtype={"doc_id": str})
    pd.testing.assert_frame_equal(saved, docs, check_dtype=False)
    record = json.loads((tmp_path / "eval.json").read_text())
    assert (record["precision"], record["device"]) == ("fp32", "cpu")
    assert (record["window"], record["stride"], record["min_left_context"]) == (16, 8, 8)


def test_score_slices_refuses_ids_outside_the_model(env, tmp_path):
    torch.manual_seed(0)
    small = ProxyLM(ModelConfig(vocab_size=100, n_layer=1, d_model=32, n_head=4, ffn_hidden=64))
    with pytest.raises(ValueError, match="vocabulary"):
        score(env, small, tmp_path)


# ------------------------------------------------------------------------------------------------------------ the CLI
def _train(env, out):
    return train.main(["--mix", str(env / "B0.yaml"), "--shards", str(env / "train"), "--eval-shards",
                       str(env / "eval"), "--seed", "1", "--tokens", "256", "--rows", "2", "--seq-len", "64",
                       "--device", "cpu", "--out", str(out), "--tokenizer", str(env / "tokenizer.json"), *TINY])


def _step0(env, out):
    eval_bpb.main(["--step", "0", "--seed", "1", "--tokenizer", str(env / "tokenizer.json"), "--eval-shards",
                   str(env / "eval"), "--device", "cpu", "--seq-len", "64", "--out", str(out), *TINY])


def test_cli_step_0_scores_the_untrained_init(env, tmp_path):
    _step0(env, tmp_path / "a")
    _step0(env, tmp_path / "b")
    record = json.loads((tmp_path / "a" / "eval.json").read_text())
    assert record["step"] == 0
    a = pd.read_csv(tmp_path / "a" / "docs.csv.gz")
    pd.testing.assert_frame_equal(a, pd.read_csv(tmp_path / "b" / "docs.csv.gz"))
    # an untrained model: about ln(V) nats a token
    assert a["bits"].sum() / a["tokens"].sum() == pytest.approx(math.log2(VOCAB), rel=0.1)


def test_cli_scores_a_finished_run_and_analyze_reads_it(env, tmp_path):
    out = tmp_path / "runs" / "s1"
    manifest = _train(env, out)
    eval_bpb.main(["--run", str(out), "--eval-shards", str(env / "eval"), "--device", "cpu"])
    record = json.loads((out / "eval" / "eval.json").read_text())
    assert record["model_sha256"] == manifest["model_sha256"]
    assert record["step"] == manifest["steps"]
    assert record["eval_shard_set_sha256"] == manifest["eval_shard_set_sha256"]
    [run] = analyze.load_runs(tmp_path / "runs")
    assert (run.arm, run.seed, len(run.docs)) == ("B0", 1, 20)
    # scores of the untrained init are not the run's scores
    _step0(env, out / "eval")
    with pytest.raises(ValueError, match="model.pt"):
        analyze.load_runs(tmp_path / "runs")


def test_cli_refuses_an_unfinished_run_and_other_eval_shards(env, tmp_path):
    with pytest.raises(SystemExit, match="finished run"):
        eval_bpb.main(["--run", str(tmp_path), "--eval-shards", str(env / "eval"), "--device", "cpu"])
    out = tmp_path / "s1"
    _train(env, out)
    with pytest.raises(SystemExit, match="eval shards"):
        eval_bpb.main(["--run", str(out), "--eval-shards", str(env / "long"), "--device", "cpu"])


def test_cli_step_needs_seed_and_out(env, tmp_path):
    with pytest.raises(SystemExit):
        eval_bpb.main(["--step", "0", "--eval-shards", str(env / "eval"), "--device", "cpu", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        eval_bpb.main(["--step", "0", "--seed", "1", "--eval-shards", str(env / "eval"), "--device", "cpu"])


def test_refuses_a_folder_without_eval_shards(env):
    with pytest.raises(SystemExit, match="no eval shards"):
        shards(env, "train")


# ------------------------------------------------------------------------------------------------- curve checkpoints
def test_score_checkpoint_subset(env, tmp_path):
    rng = random.Random(2)
    for name, lane in (("en_global", "english"), ("indic.hi", "indic")):
        write_shard(_docs(name, 130, rng, words=(2, 6)), env / "tokenizer.json", tmp_path / "eval" / name,
                    pack_id=name, lane=lane, split="eval", source_id=name, lang=None, slice_name=name)
    run = tmp_path / "run"
    manifest = train.main(["--mix", str(env / "B0.yaml"), "--shards", str(env / "train"), "--eval-shards",
                           str(tmp_path / "eval"), "--seed", "1", "--tokens", "384", "--rows", "2", "--seq-len", "64",
                           "--save-every", "1", "--device", "cpu", "--out", str(run), "--tokenizer",
                           str(env / "tokenizer.json"), *TINY])

    docs = eval_bpb.score_checkpoint(run, 2, tmp_path / "eval", device="cpu")

    out = run / "eval_curve" / "step_2"
    first = [doc_id for name in ("en_global", "indic.hi")
             for doc_id in pd.read_parquet(tmp_path / "eval" / f"{name}.docs.parquet")["doc_id"][:100]]
    assert list(docs["doc_id"]) == first and list(docs.groupby("slice").size()) == [100, 100]
    pd.testing.assert_frame_equal(pd.read_csv(out / "docs.csv.gz", dtype={"doc_id": str}), docs, check_dtype=False)
    record = json.loads((out / "eval.json").read_text())
    assert (record["step"], record["docs_per_slice"], record["docs"]) == (2, 100, 200)
    assert (record["arm"], record["seed"], record["replica"]) == ("B0", 1, None)
    assert record["run_model_sha256"] == manifest["model_sha256"] and record["model_sha256"] is None
    assert record["checkpoint_sha256"] == hashlib.sha256((run / "ckpt_2.pt").read_bytes()).hexdigest()
    listed = "".join(f"{row.slice}\t{row.doc_id}\n" for row in docs.itertuples())
    assert record["doc_ids_sha256"] == hashlib.sha256(listed.encode()).hexdigest()

    # the checkpoint's model, not the final one
    saved = torch.load(run / "ckpt_2.pt", weights_only=True)
    model = ProxyLM(ModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    whole = score(env, model, tmp_path / "whole", folder=tmp_path / "eval", seq_len=64)
    merged = docs.merge(whole, on=["slice", "doc_id"], suffixes=("", "_whole"))
    assert len(merged) == 200 and merged["bits"].to_numpy() == pytest.approx(merged["bits_whole"].to_numpy(), rel=1e-5)
    eval_bpb.score_run(run, tmp_path / "eval", device="cpu")
    final = pd.read_csv(run / "eval" / "docs.csv.gz", dtype={"doc_id": str})
    assert not np.allclose(docs.merge(final, on=["slice", "doc_id"], suffixes=("", "_final"))["bits_final"],
                           merged["bits"])

    # the CLI: several steps at once, into another folder
    eval_bpb.main(["--run", str(run), "--eval-shards", str(tmp_path / "eval"), "--device", "cpu", "--curve-steps",
                   "1,2", "--curve-docs", "3", "--out", str(tmp_path / "curves")])
    for step in (1, 2):
        record = json.loads((tmp_path / "curves" / f"step_{step}" / "eval.json").read_text())
        assert (record["step"], record["docs"]) == (step, 6)

    with pytest.raises(SystemExit, match="step 4"):
        eval_bpb.score_checkpoint(run, 4, tmp_path / "eval", device="cpu")
    shutil.copyfile(run / "ckpt_1.pt", run / "ckpt_9.pt")
    with pytest.raises(SystemExit, match="is of step 1"):
        eval_bpb.score_checkpoint(run, 9, tmp_path / "eval", device="cpu")
    with pytest.raises(SystemExit, match="eval shards"):
        eval_bpb.score_checkpoint(run, 2, env / "eval", device="cpu")

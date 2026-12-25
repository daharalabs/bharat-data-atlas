# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/tests/test_train.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: bda-shard-v1 fixtures; tests of the schedule, optimizers, fp16 guard, checkpoints, resume and branch.
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import pytest
import torch

from bda.proxy import mixture, train
from bda.proxy.mixture import MixtureSampler, load_mix
from bda.proxy.model import ModelConfig, ProxyLM
from bda.proxy.shards import discover_shards, write_shard
from bda.tokenizer.train_bpe import save, train_raw

# the tiny fixture packs may wrap; the sampler's own tests check the warning
pytestmark = pytest.mark.filterwarnings("ignore:pack .* so documents repeat:RuntimeWarning")

TINY = ["--n-layer", "2", "--d-model", "64", "--n-head", "4", "--ffn-hidden", "128"]
ROWS, SEQ = 2, 64
STEP = ROWS * SEQ
PACKS = {"en-a": ("english", 200), "code-a": ("code", 200), "fineweb-2.hi": ("indic", 100),
         "fineweb-2.bn": ("indic", 100)}
MIX_A = "name: A\nlanes: {english: 0.5, code: 0.35, indic: 0.15}\nexact_lane: indic\n"
MIX_B = "name: B\nlanes: {english: 0.2, code: 0.65, indic: 0.15}\nexact_lane: indic\n"
_WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "again", "def", "return", "x", "3.14", "{",
          "}", "(", ")", ":", ",", ".", "আমি", "বাংলায়", "গান", "গাই", "কথা", "বলি", "नमस्ते", "दुनिया"]
_TEXT = ["the quick brown fox jumps over the lazy dog, again and again", "আমি বাংলায় গান গাই। আমি বাংলায় কথা বলি।",
         "def f(x):\n    return {'a': x[0] >= 3.14}", "नमस्ते दुनिया 😀 🇮🇳"]


def make_tokenizer(folder: Path, texts) -> Path:
    tokenizer = train_raw(texts * 20, 298, 2)
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    return save(tokenizer, folder / "tokenizer.json")


def make_shards(root: Path, tokenizer: Path, *, split: str = "train", seed: int = 1, packs=PACKS) -> Path:
    rng = random.Random(seed)
    for pack, (lane, n_docs) in packs.items():
        docs = [(f"{pack}-{i}", f"{pack} {i}: " + " ".join(rng.choices(_WORDS, k=rng.randint(3, 40))))
                for i in range(n_docs)]
        write_shard(docs, tokenizer, root / f"{split}-{pack}", pack_id=pack, lane=lane, split=split, source_id=pack,
                    lang=None)
    return root


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("train_env")
    tok = make_tokenizer(d, _TEXT)
    make_shards(d / "shards", tok)
    make_shards(d / "eval", tok, split="eval", packs={"slice": ("english", 3)})
    (d / "A.yaml").write_text(MIX_A)
    (d / "B.yaml").write_text(MIX_B)
    return d


def argv(env, out, *, steps=8, mix="A", seed=1, shards=None, tokenizer=None, extra=()):
    return ["--mix", str(env / f"{mix}.yaml"), "--shards", str(shards or env / "shards"), "--seed", str(seed),
            "--tokens", str(steps * STEP), "--rows", str(ROWS), "--seq-len", str(SEQ), "--device", "cpu",
            "--out", str(out), "--tokenizer", str(tokenizer or env / "tokenizer.json"), *TINY, *extra]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def losses(out):
    return [row["loss"] for row in jsonl(Path(out) / "metrics.jsonl")]


def weights(out):
    return torch.load(Path(out) / "model.pt", weights_only=True)["state_dict"]


def assert_same_weights(a, b):
    wa, wb = weights(a), weights(b)
    assert wa.keys() == wb.keys()
    assert [k for k in wa if not torch.equal(wa[k], wb[k])] == []


def checkpoints(out):
    return sorted(int(p.stem.removeprefix("ckpt_")) for p in Path(out).glob("ckpt_*.pt"))


# --------------------------------------------------------------------------------------- schedule and optimizers
def test_schedule_for_100m():
    assert train.STEP_TOKENS == 16 * 1024
    assert train.schedule_for(100_000_000) == {"total_steps": 6103, "warmup_steps": 305, "decay_start": 5188,
                                               "checkpoint_steps": [4272, 5188]}
    assert train.schedule_for(10_000_000)["checkpoint_steps"] == []
    # the second branch point is where the decay starts, also where 85M tokens would round to another step
    s = train.schedule_for(100_000_000, 1_700_000)
    assert s["decay_start"] == 49 != round(85_000_000 / 1_700_000) and s["checkpoint_steps"] == [41, 49]


def test_lr_scale_shape():
    s = {"total_steps": 6103, "warmup_steps": 305, "decay_start": 5188}
    assert train.lr_scale(1, **s) == pytest.approx(1 / 305)
    assert train.lr_scale(305, **s) == 1.0
    assert train.lr_scale(5188, **s) == 1.0
    assert train.lr_scale(5646, **s) == pytest.approx(0.4995, abs=1e-4)
    assert train.lr_scale(6103, **s) == 0.0
    branch = {"total_steps": 40, "warmup_steps": 0, "decay_start": 30}
    assert train.lr_scale(21, **branch) == 1.0 and train.lr_scale(35, **branch) == 0.5


def test_optimizer_groups():
    model = ProxyLM(ModelConfig(vocab_size=300, n_layer=2, d_model=64, n_head=4, ffn_hidden=128))
    muon, adamw = train.build_optimizers(model)
    assert isinstance(muon, torch.optim.Muon) and isinstance(adamw, torch.optim.AdamW)
    assert muon.ns_dtype == torch.float32
    assert train.build_optimizers(model, ns_dtype=torch.bfloat16)[0].ns_dtype == torch.bfloat16
    in_muon = {id(p) for g in muon.param_groups for p in g["params"]}
    in_adamw = {id(p) for g in adamw.param_groups for p in g["params"]}
    assert id(model.embed.weight) in in_muon
    assert id(model.norm.weight) in in_adamw and id(model.blocks[0].n1.weight) in in_adamw
    assert not in_muon & in_adamw and in_muon | in_adamw == {id(p) for p in model.parameters()}
    assert sum(len(g["params"]) for o in (muon, adamw) for g in o.param_groups) == len(list(model.parameters()))
    m, a = muon.param_groups[0], adamw.param_groups[0]
    assert (m["lr"], m["momentum"], m["nesterov"], m["ns_steps"], m["weight_decay"], m["adjust_lr_fn"]) == (
        0.006, 0.95, True, 5, 0.0, "original")
    assert (a["lr"], a["betas"], a["eps"], a["weight_decay"]) == (0.001, (0.9, 0.999), 1e-8, 0.0)


# ------------------------------------------------------------------------------------------------ precision, fp16
def test_resolve_precision(monkeypatch):
    asked = []

    def supported(including_emulation=True):
        asked.append(including_emulation)
        return including_emulation  # a T4: bf16 only by emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    assert train.resolve_precision("cuda", "auto") == "fp16" and asked == [False]
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert train.resolve_precision("cuda", "auto") == "bf16"
    assert train.resolve_precision("mps", "auto") == "bf16"
    assert train.resolve_precision("cpu", "auto") == "fp32"
    assert train.resolve_precision("cuda", "fp16") == "fp16"
    with pytest.raises(SystemExit, match="fp16 needs cuda"):
        train.resolve_precision("mps", "fp16")


def test_ns_dtype_follows_native_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported",
                        lambda including_emulation=True: including_emulation)  # a T4
    assert train.ns_dtype_for("cuda") == torch.float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert train.ns_dtype_for("cuda") == torch.bfloat16
    assert train.ns_dtype_for("mps") == torch.bfloat16 and train.ns_dtype_for("cpu") == torch.float32


def test_a_run_gives_muon_the_ns_dtype_of_its_device(env, tmp_path, monkeypatch):
    real, seen = train.optimizer_step, []

    def note_then_step(model, optimizers, scaler=None):
        seen.append(optimizers[0].ns_dtype)
        return real(model, optimizers, scaler)

    monkeypatch.setattr(train, "ns_dtype_for", lambda device: torch.bfloat16)  # as on a device with its own bf16
    monkeypatch.setattr(train, "optimizer_step", note_then_step)
    m = train.main(argv(env, tmp_path / "r", steps=1))
    assert seen == [torch.bfloat16] and m["ns_dtype"] == "bf16"


def test_fp16_needs_cuda(env, tmp_path):
    with pytest.raises(SystemExit, match="fp16 needs cuda"):
        train.main(argv(env, tmp_path / "r", extra=["--precision", "fp16"]))
    assert not (tmp_path / "r" / "metrics.jsonl").exists()


def test_scaler_skip_guard():
    train.check_scaler(5, 10, 3.0)  # up to 5 skips are a GradScaler finding its scale
    with pytest.raises(RuntimeError, match="skipped 6 of 10"):
        train.check_scaler(6, 10, 3.0)
    train.check_scaler(10, 1000, 3.0)  # then up to 1%
    with pytest.raises(RuntimeError, match="skipped 11 of 1000"):
        train.check_scaler(11, 1000, 3.0)
    train.check_scaler(9, 10_000, 3.0, consecutive=9)
    with pytest.raises(RuntimeError, match="10 consecutive"):
        train.check_scaler(10, 10_000, 3.0, consecutive=10)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="non-finite loss"):
            train.check_scaler(0, 10, bad)


def _tiny_model_with_grads():
    torch.manual_seed(0)
    model = ProxyLM(ModelConfig(vocab_size=50, n_layer=1, d_model=16, n_head=2, ffn_hidden=32))
    optimizers = train.build_optimizers(model)
    x = torch.randint(0, 50, (1, 8))
    return model, optimizers, x


def test_overflowed_step_moves_neither_optimizer_and_lowers_the_scale():
    model, optimizers, x = _tiny_model_with_grads()
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    nll, n = model.loss_sum(x, x)
    scaler.scale(nll / n).backward()
    model.norm.weight.grad[0] = float("inf")  # an AdamW parameter only
    norm, skipped = train.optimizer_step(model, optimizers, scaler)
    assert skipped and not math.isfinite(norm)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert scaler.get_scale() == 512.0
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    nll, n = model.loss_sum(x, x)
    scaler.scale(nll / n).backward()
    norm, skipped = train.optimizer_step(model, optimizers, scaler)
    assert not skipped and math.isfinite(norm)
    assert not torch.equal(model.embed.weight, before["embed.weight"])
    assert not torch.equal(model.norm.weight, before["norm.weight"])


def test_nonfinite_gradient_without_scaler_raises():
    model, optimizers, x = _tiny_model_with_grads()
    before = model.embed.weight.detach().clone()
    nll, n = model.loss_sum(x, x)
    (nll / n).backward()
    model.norm.weight.grad[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite gradient"):
        train.optimizer_step(model, optimizers)
    assert torch.equal(model.embed.weight, before)


@pytest.fixture
def cpu_fp16(monkeypatch):
    """The fp16 path of a whole run on the CPU: float16 autocast and a CPU GradScaler stand in for the T4's."""
    real = torch.amp.GradScaler
    monkeypatch.setattr(train, "resolve_precision", lambda device, precision: "fp16")
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: real("cpu", init_scale=1024.0))


def test_fp16_run_saves_and_restores_the_scaler(env, tmp_path, cpu_fp16):
    train.main(argv(env, tmp_path / "straight", steps=8))
    train.main(argv(env, tmp_path / "split", steps=8, extra=["--stop-after", "4"]))
    ckpt = torch.load(tmp_path / "split" / "ckpt_4.pt", weights_only=True)
    assert ckpt["precision"] == "fp16" and ckpt["scaler"]["_growth_tracker"] == 4  # steps since the last overflow
    train.main(argv(env, tmp_path / "split", steps=8, extra=["--resume", "--stop-after", "6"]))
    assert torch.load(tmp_path / "split" / "ckpt_6.pt", weights_only=True)["scaler"]["_growth_tracker"] == 6
    m = train.main(argv(env, tmp_path / "split", steps=8, extra=["--resume"]))
    assert m["precision"] == "fp16" and m["scaler_skipped_steps"] == 0
    assert losses(tmp_path / "split") == losses(tmp_path / "straight")
    assert_same_weights(tmp_path / "split", tmp_path / "straight")


def _always_skips(*args):
    return float("inf"), True


def test_a_run_whose_steps_are_skipped_stops(env, tmp_path, cpu_fp16, monkeypatch):
    monkeypatch.setattr(train, "optimizer_step", _always_skips)
    train.main(argv(env, tmp_path / "r", steps=20, extra=["--stop-after", "4"]))
    with pytest.raises(RuntimeError, match="skipped 6 of 6 steps"):  # the count is carried over the resume
        train.main(argv(env, tmp_path / "r", steps=20, extra=["--resume"]))
    assert not (tmp_path / "r" / "run_manifest.json").exists()


def test_ten_skips_in_a_row_stop_the_run(env, tmp_path, cpu_fp16, monkeypatch):
    monkeypatch.setattr(train, "SKIP_FLOOR", 1000)  # only the run of skips can stop it
    monkeypatch.setattr(train, "optimizer_step", _always_skips)
    train.main(argv(env, tmp_path / "r", steps=20, extra=["--stop-after", "6"]))
    with pytest.raises(RuntimeError, match="10 consecutive"):
        train.main(argv(env, tmp_path / "r", steps=20, extra=["--resume"]))
    assert len(losses(tmp_path / "r")) == 10


def test_a_good_step_ends_a_run_of_skips(env, tmp_path, cpu_fp16, monkeypatch):
    calls = []

    def nine_skips_then_a_good_step(*args):
        calls.append(1)
        return (1.0, False) if len(calls) % 10 == 0 else (float("inf"), True)

    monkeypatch.setattr(train, "SKIP_FLOOR", 1000)
    monkeypatch.setattr(train, "optimizer_step", nine_skips_then_a_good_step)
    assert train.main(argv(env, tmp_path / "r", steps=25))["scaler_skipped_steps"] == 23


def test_every_metrics_row_has_the_scale(env, tmp_path, cpu_fp16, monkeypatch):
    real, calls = train.optimizer_step, []

    def overflow_at_step_3(model, optimizers, scaler):
        calls.append(1)
        if len(calls) == 3:
            model.norm.weight.grad[0] = float("inf")
        return real(model, optimizers, scaler)

    monkeypatch.setattr(train, "optimizer_step", overflow_at_step_3)
    m = train.main(argv(env, tmp_path / "r", steps=4))
    rows = jsonl(tmp_path / "r" / "metrics.jsonl")
    assert [(r["skipped"], r["scaler_scale"]) for r in rows] == [(False, 1024.0), (False, 1024.0), (True, 512.0),
                                                                 (False, 512.0)]
    assert rows[2]["grad_norm"] is None and m["scaler_skipped_steps"] == 1


def test_a_nonfinite_loss_stops_the_run_before_the_step(env, tmp_path, monkeypatch):
    real = ProxyLM.loss_sum

    def nan_loss(*args, **kwargs):
        nll, n = real(*args, **kwargs)
        return nll * float("nan"), n

    stepped = []
    monkeypatch.setattr(ProxyLM, "loss_sum", nan_loss)
    monkeypatch.setattr(train, "optimizer_step", lambda *args: stepped.append(1))
    with pytest.raises(RuntimeError, match="non-finite loss"):
        train.main(argv(env, tmp_path / "r", steps=4))
    assert not stepped and not list((tmp_path / "r").glob("*.pt"))


# ------------------------------------------------------------------------------------------------------- one run
def test_first_loss_near_ln_vocab(env, tmp_path):
    out = tmp_path / "r"
    returned = train.main(argv(env, out, steps=4, extra=["--eval-shards", str(env / "eval")]))
    rows = jsonl(out / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3, 4]
    m = json.loads((out / "run_manifest.json").read_text())
    assert m == json.loads(json.dumps(returned))
    assert m["vocab_size"] == 300 and abs(rows[0]["loss"] - math.log(300)) < 0.3
    assert m["first_step_loss"] == rows[0]["loss"] and m["final"] == rows[-1]
    assert (m["arm"], m["mix_name"], m["seed"], m["steps"], m["step_tokens"], m["total_tokens"]) == ("A", "A", 1, 4,
                                                                                                    STEP, 4 * STEP)
    assert m["platform"] == "cpu" and m["precision"] == "fp32" and m["device"] == "cpu"
    assert m["ns_dtype"] == "fp32" and m["resume_mismatches"] == [] and rows[0]["scaler_scale"] is None
    assert m["scaler_skipped_steps"] == 0 and m["branch"] is None and m["branch_pending_tokens_dropped"] is None
    assert m["tokens_per_s_mean"] is None  # nothing left after the first 20 steps
    assert m["torch"] == torch.__version__ and m["git"]["commit"]
    assert m["weights_sha256"] == load_mix(env / "A.yaml").sha256 and m["lane_weights"]["indic"] == 0.15
    assert m["tokenizer_sha256"] == hashlib.sha256((env / "tokenizer.json").read_bytes()).hexdigest()
    assert m["model_sha256"] == hashlib.sha256((out / "model.pt").read_bytes()).hexdigest()
    assert len(m["train_shard_manifests_sha256"]) == len(PACKS) == m["train_shards"] and m["train_shard_set_sha256"]
    assert m["eval_shard_set_sha256"]
    assert set(m["code_files_sha256"]) >= {"train.py", "mixture.py", "model.py", "shards.py"}
    comp = jsonl(out / "composition.jsonl")
    assert [c["step"] for c in comp] == [1, 2, 3, 4]
    assert all(sum(c["lane_tokens"].values()) == STEP and set(c["pack_epochs"]) == set(PACKS) for c in comp)
    assert m["pack_epochs"] == comp[-1]["pack_epochs"]
    assert torch.load(out / "model.pt", weights_only=True)["step"] == 4
    assert checkpoints(out) == []
    assert not list(out.glob("*.tmp"))


def test_tokens_per_s_mean_skips_the_first_20_steps(env, tmp_path):
    m = train.main(argv(env, tmp_path / "r", steps=23))
    rows = jsonl(tmp_path / "r" / "metrics.jsonl")[20:]
    assert m["tokens_per_s_mean"] == pytest.approx(3 * STEP / sum(r["wall_step_s"] for r in rows))


def test_train_refuses_tokenizer_mismatch(env, tmp_path):
    other = make_tokenizer(tmp_path, [t + " other words entirely zyx" for t in _TEXT])
    with pytest.raises(ValueError, match="made with the tokenizer"):
        train.main(argv(env, tmp_path / "r", tokenizer=other))
    # eval shards of another tokenizer stop the run before it trains, not after
    make_shards(tmp_path / "eval", other, split="eval", packs={"slice": ("english", 3)})
    with pytest.raises(ValueError, match="made with the tokenizer"):
        train.main(argv(env, tmp_path / "s", extra=["--eval-shards", str(tmp_path / "eval")]))
    assert not list(tmp_path.glob("[rs]/metrics.jsonl"))


def test_refuses_an_eval_folder_without_eval_shards(env, tmp_path):
    with pytest.raises(SystemExit, match="no eval shards"):
        train.main(argv(env, tmp_path / "r", extra=["--eval-shards", str(env / "shards")]))
    assert not (tmp_path / "r" / "metrics.jsonl").exists()


def test_refuses_out_inside_repo(env, tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    for bad in (repo, repo / "experiments" / "B0" / "run", repo / "data" / "other"):
        with pytest.raises(SystemExit, match="inside the repository"):
            train.main(argv(env, bad, steps=1))
    assert not (repo / "experiments").exists()
    train.main(argv(env, repo / "data" / "runs" / "r", steps=1))
    assert (repo / "data" / "runs" / "r" / "run_manifest.json").exists()


def test_finished_and_partial_runs_are_not_overwritten(env, tmp_path):
    train.main(argv(env, tmp_path / "done", steps=2))
    for extra in ([], ["--resume"]):
        with pytest.raises(SystemExit, match="finished run"):
            train.main(argv(env, tmp_path / "done", steps=2, extra=extra))
    assert train.main(argv(env, tmp_path / "part", steps=6, extra=["--stop-after", "3"])) is None
    assert checkpoints(tmp_path / "part") == [3] and not (tmp_path / "part" / "model.pt").exists()
    with pytest.raises(SystemExit, match="--resume"):
        train.main(argv(env, tmp_path / "part", steps=6))
    with pytest.raises(SystemExit, match="no checkpoint"):
        train.main(argv(env, tmp_path / "empty", steps=6, extra=["--resume"]))


@pytest.mark.parametrize(("change", "match"), [
    ({"seed": 2}, "seed"), ({"mix": "B"}, "mix_sha256"), ({"steps": 12}, "schedule")])
def test_resume_refuses_another_run(env, tmp_path, change, match):
    train.main(argv(env, tmp_path / "r", steps=6, extra=["--stop-after", "3"]))
    kwargs = {"steps": 6, **change}
    with pytest.raises(SystemExit, match=match):
        train.main(argv(env, tmp_path / "r", extra=["--resume"], **kwargs))
    assert checkpoints(tmp_path / "r") == [3] and len(losses(tmp_path / "r")) == 3


# --------------------------------------------------------------------------------------------- checkpoints, resume
def test_resume_is_bit_for_bit(env, tmp_path):
    train.main(argv(env, tmp_path / "straight", steps=40))
    assert train.main(argv(env, tmp_path / "split", steps=40, extra=["--stop-after", "20"])) is None
    torch.manual_seed(999)  # the resumed process does not have the first one's generator state
    train.main(argv(env, tmp_path / "split", steps=40, extra=["--resume"]))
    assert len(losses(tmp_path / "straight")) == 40
    assert losses(tmp_path / "split") == losses(tmp_path / "straight")
    assert_same_weights(tmp_path / "split", tmp_path / "straight")
    assert jsonl(tmp_path / "split" / "composition.jsonl") == jsonl(tmp_path / "straight" / "composition.jsonl")


def test_resume_after_a_crash_truncates_the_logs(env, tmp_path, monkeypatch):
    train.main(argv(env, tmp_path / "straight", steps=16))
    real, calls = train.optimizer_step, []

    def dies_at_step_14(*args):
        calls.append(1)
        if len(calls) == 14:
            raise KeyboardInterrupt
        return real(*args)

    with monkeypatch.context() as m:
        m.setattr(train, "optimizer_step", dies_at_step_14)
        with pytest.raises(KeyboardInterrupt):
            train.main(argv(env, tmp_path / "r", steps=16, extra=["--save-every", "5"]))
    assert checkpoints(tmp_path / "r") == [5, 10] and len(losses(tmp_path / "r")) == 13
    with (tmp_path / "r" / "composition.jsonl").open("a") as file:
        file.write('{"step": 14, "lane_tok')  # the line the process was writing when it was killed
    train.main(argv(env, tmp_path / "r", steps=16, extra=["--save-every", "5", "--resume"]))
    assert [c["step"] for c in jsonl(tmp_path / "r" / "composition.jsonl")] == list(range(1, 17))
    assert losses(tmp_path / "r") == losses(tmp_path / "straight")
    assert_same_weights(tmp_path / "r", tmp_path / "straight")


def test_keeps_two_rolling_checkpoints_and_the_named_ones(env, tmp_path, monkeypatch):
    real = train.schedule_for
    monkeypatch.setattr(train, "schedule_for",
                        lambda tokens, step_tokens: {**real(tokens, step_tokens), "checkpoint_steps": [7, 12]})
    m = train.main(argv(env, tmp_path / "r", steps=30, extra=["--save-every", "5"]))
    assert checkpoints(tmp_path / "r") == [7, 12, 20, 25]
    assert m["disk"]["max_checkpoints"] == 4
    size = (tmp_path / "r" / "ckpt_25.pt").stat().st_size
    assert size == pytest.approx(m["disk"]["ckpt_bytes_estimate"], rel=0.25)
    assert m["disk"]["total_bytes_estimate"] > 4 * m["disk"]["ckpt_bytes_estimate"]


def test_resume_warns_about_and_records_another_torch_or_code(env, tmp_path):
    train.main(argv(env, tmp_path / "r", steps=8, extra=["--stop-after", "3"]))
    path = tmp_path / "r" / "ckpt_3.pt"
    ckpt = torch.load(path, weights_only=True)
    assert ckpt["torch"] == torch.__version__ and set(ckpt["code_files_sha256"]) >= {"train.py", "muon.py"}
    ckpt["torch"] = "0.0.1"
    ckpt["code_files_sha256"]["model.py"] = "0" * 64
    torch.save(ckpt, path)
    with pytest.warns(RuntimeWarning, match="0.0.1"):
        train.main(argv(env, tmp_path / "r", steps=8, extra=["--resume", "--stop-after", "5"]))
    m = train.main(argv(env, tmp_path / "r", steps=8, extra=["--resume"]))  # kept by the next resume too
    assert m["resume_mismatches"] == [
        {"step": 3, "key": "torch", "checkpoint": "0.0.1", "resumed_with": torch.__version__},
        {"step": 3, "key": "code_files_sha256", "files": ["model.py"]}]


# --------------------------------------------------------------------------------------------------------- branch
@pytest.fixture(scope="module")
def parent(env, tmp_path_factory):
    out = tmp_path_factory.mktemp("parent") / "A"
    train.main(argv(env, out, steps=40, extra=["--stop-after", "20"]))
    return out / "ckpt_20.pt"


def branch_argv(env, out, parent, *, decay_start=30, steps=20, extra=(), **kwargs):
    extra = ["--branch-from", str(parent), "--decay-start", str(decay_start), *extra]
    return argv(env, out, mix=kwargs.pop("mix", "B"), steps=steps, extra=extra, **kwargs)


def _sampler(env, mix, ckpt):
    sha = ckpt["tokenizer_sha256"]
    eos = json.loads((env / "shards" / "train-en-a.json").read_text())["eos_id"]
    return MixtureSampler(discover_shards(env / "shards", "train", sha), load_mix(env / f"{mix}.yaml"), seed=1,
                          rows=ROWS, seq_len=SEQ, bos_id=eos, eos_id=eos)


def test_branch_continues_pack_cursors(env, tmp_path, parent, monkeypatch):
    real, drawn = mixture.PackStream.next_doc, {}

    def spy(stream):
        doc = real(stream)
        drawn.setdefault(stream.pack_id, []).append(doc.tobytes())
        return doc

    with monkeypatch.context() as m:
        m.setattr(mixture.PackStream, "next_doc", spy)
        manifest = train.main(branch_argv(env, tmp_path / "b", parent))
    ckpt = torch.load(parent, weights_only=True)
    ahead = _sampler(env, "A", ckpt)
    ahead.load_state_dict(ckpt["sampler_state"])
    assert set(drawn) == set(PACKS)
    for pack, docs in drawn.items():
        assert ckpt["sampler_state"]["pack_cursors"][pack] != [0, 0]
        assert docs == [ahead.packs[pack].next_doc().tobytes() for _ in docs], pack

    assert manifest["branch"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    assert manifest["branch_parent_step"] == 20
    assert manifest["branch_parent_mix_sha256"] == ckpt["mix_sha256"]
    assert manifest["branch_pending_tokens_dropped"] == ckpt["sampler_state"]["pending_tokens"] > 0
    assert (manifest["arm"], manifest["mix_name"], manifest["steps"]) == ("B@20", "B", 40)
    rows = jsonl(tmp_path / "b" / "metrics.jsonl")
    assert [r["step"] for r in rows] == list(range(21, 41))
    assert [r["lr_scale"] for r in rows] == [1.0] * 10 + [(40 - s) / 10 for s in range(31, 41)]
    assert [c["step"] for c in jsonl(tmp_path / "b" / "composition.jsonl")] == list(range(21, 41))


def test_branch_starts_from_the_parents_weights_and_optimizer_state(env, tmp_path, parent, monkeypatch):
    ckpt = torch.load(parent, weights_only=True)
    real, calls = train.optimizer_step, []

    def check_then_step(model, optimizers, scaler=None):
        if not calls:  # the first step's gradients are there, nothing has been updated
            state = model.state_dict()
            assert state.keys() == ckpt["model"].keys()
            assert [k for k in state if not torch.equal(state[k], ckpt["model"][k])] == []
            for name, optimizer, keys in zip(("muon", "adamw"), optimizers,
                                             ({"momentum_buffer"}, {"exp_avg", "exp_avg_sq", "step"}), strict=True):
                mine, theirs = optimizer.state_dict()["state"], ckpt[name]["state"]
                assert theirs and mine.keys() == theirs.keys()
                for i in theirs:
                    assert mine[i].keys() == theirs[i].keys() == keys
                    assert all(torch.equal(mine[i][k], theirs[i][k]) for k in keys), (name, i)
        calls.append(1)
        return real(model, optimizers, scaler)

    monkeypatch.setattr(train, "optimizer_step", check_then_step)
    train.main(branch_argv(env, tmp_path / "b", parent))
    assert len(calls) == 20


def test_continuing_the_same_mix_goes_through_the_branch_path(env, tmp_path, parent):
    m = train.main(branch_argv(env, tmp_path / "a", parent, mix="A"))
    assert m["arm"] == "A@20" and m["branch"] and m["branch_pending_tokens_dropped"] > 0


def test_branch_resume_is_bit_for_bit(env, tmp_path, parent):
    train.main(branch_argv(env, tmp_path / "straight", parent))
    assert train.main(branch_argv(env, tmp_path / "split", parent, extra=["--stop-after", "27"])) is None
    train.main(branch_argv(env, tmp_path / "split", parent, extra=["--resume"]))
    assert losses(tmp_path / "split") == losses(tmp_path / "straight")
    assert_same_weights(tmp_path / "split", tmp_path / "straight")
    a, b = (json.loads((tmp_path / n / "run_manifest.json").read_text()) for n in ("straight", "split"))
    assert a["branch"] == b["branch"] and a["branch_pending_tokens_dropped"] == b["branch_pending_tokens_dropped"]


def test_branch_refusals(env, tmp_path, parent):
    with pytest.raises(SystemExit, match="--decay-start"):
        train.main(argv(env, tmp_path / "a", extra=["--branch-from", str(parent)]))
    with pytest.raises(SystemExit, match="--branch-from"):
        train.main(argv(env, tmp_path / "a", extra=["--decay-start", "5"]))
    with pytest.raises(SystemExit, match="decay-start"):
        train.main(branch_argv(env, tmp_path / "a", parent, decay_start=10))
    with pytest.raises(SystemExit, match="seed"):
        train.main(branch_argv(env, tmp_path / "a", parent, seed=2))
    # a pack that was rebuilt with other documents: the parent's cursor means nothing on it
    other = tmp_path / "shards"
    shutil.copytree(env / "shards", other)
    make_shards(other, env / "tokenizer.json", seed=7, packs={"code-a": PACKS["code-a"]})
    with pytest.raises(SystemExit, match="code-a"):
        train.main(branch_argv(env, tmp_path / "a", parent, shards=other))
    assert not (tmp_path / "a" / "metrics.jsonl").exists()


def _altered(parent: Path, path: Path, **changes) -> dict:
    """A copy of ``parent``'s checkpoint at ``path`` with ``changes``; a value of None takes the key away."""
    ckpt = torch.load(parent, weights_only=True)
    for key, value in changes.items():
        if value is None:
            del ckpt[key]
        else:
            ckpt[key] = value
    torch.save(ckpt, path)
    return ckpt


def test_branch_inherits_parent_mismatches_and_warns(env, tmp_path, parent):
    inherited = {"step": 10, "key": "code_files_sha256", "files": ["model.py"]}
    ckpt = _altered(parent, tmp_path / "old.pt", torch="0.0.0", resume_mismatches=[inherited])
    assert set(ckpt["git"]) == {"commit", "dirty"}
    with pytest.warns(RuntimeWarning, match="branched from a parent") as warned:
        m = train.main(branch_argv(env, tmp_path / "b", tmp_path / "old.pt", extra=["--stop-after", "27"]))
    assert m is None
    said = [str(w.message) for w in warned if "another" in str(w.message)]
    assert len(said) == 2 and not any("resuming" in s for s in said)  # once per entry
    assert "another code_files_sha256" in said[0] and "model.py" in said[0]
    assert f"another torch: 0.0.0 → {torch.__version__}" in said[1]
    branch = torch.load(tmp_path / "b" / "ckpt_27.pt", weights_only=True)["branch"]
    assert branch["parent_torch"] == "0.0.0" and branch["parent_git"] == ckpt["git"]
    m = train.main(branch_argv(env, tmp_path / "b", tmp_path / "old.pt", extra=["--resume"]))
    assert m["resume_mismatches"] == [
        inherited, {"step": 20, "key": "torch", "checkpoint": "0.0.0", "resumed_with": torch.__version__}]
    assert m["branch_parent_git"] == ckpt["git"]
    train.main(branch_argv(env, tmp_path / "clean", parent))  # what is recorded changes nothing that is trained
    assert losses(tmp_path / "b") == losses(tmp_path / "clean")
    assert_same_weights(tmp_path / "b", tmp_path / "clean")


def test_branch_warns_about_a_parent_with_uncommitted_changes(env, tmp_path, parent):
    git = {"commit": "1" * 40, "dirty": True}
    _altered(parent, tmp_path / "dirty.pt", git=git)
    with pytest.warns(RuntimeWarning, match="uncommitted changes"):
        m = train.main(branch_argv(env, tmp_path / "b", tmp_path / "dirty.pt", steps=12))
    assert m["branch_parent_git"] == git and m["resume_mismatches"] == []


def test_branch_from_old_checkpoint_without_git_warns(env, tmp_path, parent):
    _altered(parent, tmp_path / "old.pt", git=None)
    with pytest.warns(RuntimeWarning, match="the parent's git state was not recorded"):
        m = train.main(branch_argv(env, tmp_path / "b", tmp_path / "old.pt", steps=12))
    assert m["branch_parent_git"] is None and m["resume_mismatches"] == []


def test_resume_from_a_checkpoint_without_git_is_bit_for_bit(env, tmp_path):
    train.main(argv(env, tmp_path / "straight", steps=8))
    train.main(argv(env, tmp_path / "split", steps=8, extra=["--stop-after", "4"]))
    path = tmp_path / "split" / "ckpt_4.pt"
    _altered(path, path, git=None)
    m = train.main(argv(env, tmp_path / "split", steps=8, extra=["--resume"]))
    assert m["resume_mismatches"] == [] and m["branch_parent_git"] is None
    assert losses(tmp_path / "split") == losses(tmp_path / "straight")
    assert_same_weights(tmp_path / "split", tmp_path / "straight")


def test_a_dirty_flag_stays_on_a_resumed_run(env, tmp_path, monkeypatch):
    now = {"commit": "c" * 40, "dirty": True}
    monkeypatch.setattr(train, "git_info", lambda: dict(now))
    assert train.main(argv(env, tmp_path / "split", steps=8, extra=["--stop-after", "3"])) is None
    now["dirty"] = False  # the tree is clean again when the run is resumed, twice
    assert train.main(argv(env, tmp_path / "split", steps=8, extra=["--resume", "--stop-after", "6"])) is None
    assert torch.load(tmp_path / "split" / "ckpt_6.pt", weights_only=True)["git"]["dirty"] is True
    m = train.main(argv(env, tmp_path / "split", steps=8, extra=["--resume"]))
    assert m["git"] == {"commit": "c" * 40, "dirty": True}
    clean = train.main(argv(env, tmp_path / "straight", steps=8))  # the flag changes nothing that is trained
    assert clean["git"]["dirty"] is False
    assert losses(tmp_path / "split") == losses(tmp_path / "straight")
    assert_same_weights(tmp_path / "split", tmp_path / "straight")


# ------------------------------------------------------------------------------------------------------------ mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_mps_bf16_run_and_resume(env, tmp_path):
    args = argv(env, tmp_path / "r", steps=4)
    args[args.index("--device") + 1] = "mps"
    assert train.main([*args, "--stop-after", "2"]) is None
    m = train.main([*args, "--resume"])
    assert (m["platform"], m["precision"], m["ns_dtype"], m["steps"]) == ("mac-mps", "bf16", "bf16", 4)
    assert abs(m["first_step_loss"] - math.log(300)) < 0.3


# ------------------------------------------------------------------------------------------------ pool supply guard
# code is the fullest pack under mix B (share 0.65): the tests size a run by how full it gets
@pytest.fixture(scope="module")
def supply(env, tmp_path_factory):
    shards = make_shards(tmp_path_factory.mktemp("supply"), env / "tokenizer.json",
                         packs=PACKS | {"en-a": ("english", 400), "code-a": ("code", 60),
                                        "fineweb-2.hi": ("indic", 200), "fineweb-2.bn": ("indic", 200)})
    sha256 = hashlib.sha256((env / "tokenizer.json").read_bytes()).hexdigest()
    pool = {s.pack_id: s.token_count for s in discover_shards(shards, "train", sha256)}
    return shards, pool["code-a"]


def steps_to_fill(pool_tokens, fill):
    """The steps of mix B that draw ``fill`` of the code pool, or just under it."""
    return math.floor(fill * pool_tokens / (0.65 * STEP))


def manifest_of(out):
    return json.loads((out / "run_manifest.json").read_text())


def test_a_run_that_would_wrap_is_refused_before_training(env, supply, tmp_path):
    shards, code = supply
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"would wrap: code-a: pool [\d,]+, needs [\d,]+"):
        train.main(argv(env, out, mix="B", shards=shards, steps=steps_to_fill(code, 1.2)))
    assert not out.exists()  # nothing written, nothing trained


def test_a_pool_under_the_supply_margin_warns_and_is_recorded(env, supply, tmp_path):
    shards, code = supply  # as B0's code pool under E18 (b): fill 0.95, no wrap
    with pytest.warns(RuntimeWarning, match="under the supply margin of 1.1.*code-a"):
        train.main(argv(env, tmp_path / "out", mix="B", shards=shards, steps=steps_to_fill(code, 0.953)))
    [row] = manifest_of(tmp_path / "out")["supply_warnings"]
    assert row["pack"] == "code-a" and row["pool_tokens"] == code and row["drawn_before"] == 0
    assert 1 / 1.1 < row["fill"] <= 1 and row["required_tokens"] > code
    assert set(row) == {"pack", "pool_tokens", "drawn_before", "draw", "fill", "required_tokens"}


def test_a_run_with_margin_to_spare_records_no_warning(env, supply, tmp_path):
    shards, code = supply
    train.main(argv(env, tmp_path / "out", mix="B", shards=shards, steps=steps_to_fill(code, 0.5)))
    assert manifest_of(tmp_path / "out")["supply_warnings"] == []


def test_a_branch_counts_what_its_parent_drew(env, supply, tmp_path):
    shards, code = supply
    steps = steps_to_fill(code, 0.6)
    parent = tmp_path / "parent"
    train.main(argv(env, parent, mix="B", shards=shards, steps=steps, extra=["--stop-after", str(steps - 1)]))

    def branch(out, new_steps, *extra):
        return train.main(argv(env, out, mix="B", shards=shards, steps=new_steps,
                               extra=["--branch-from", str(parent / f"ckpt_{steps - 1}.pt"), "--decay-start",
                                      str(steps - 1), *extra]))

    # the new steps alone would fit (0.6 of the pool), but not on top of the parent's draws
    with pytest.raises(SystemExit, match="would wrap: code-a"):
        branch(tmp_path / "long", steps)
    assert not (tmp_path / "long").exists()
    more = steps_to_fill(code, 0.35)  # about 0.93 of the pool in all
    with pytest.warns(RuntimeWarning, match="under the supply margin"):
        branch(tmp_path / "short", more, "--stop-after", str(steps))
    with pytest.warns(RuntimeWarning, match="under the supply margin"):
        branch(tmp_path / "short", more, "--resume")  # the same rows after a resume
    [row] = manifest_of(tmp_path / "short")["supply_warnings"]
    assert row["pack"] == "code-a" and 0 < row["drawn_before"] < code
    assert row["drawn_before"] + row["draw"] == pytest.approx(row["fill"] * code)


def test_max_epochs_lets_a_run_repeat_and_is_recorded(env, supply, tmp_path):
    shards, code = supply
    (tmp_path / "R.yaml").write_text(MIX_B + "max_epochs: 2\n")

    def repeating(out, fill):
        steps = steps_to_fill(code, fill)
        return train.main(argv(env, out, mix="B", shards=shards, steps=steps,
                               extra=["--mix", str(tmp_path / "R.yaml")]))

    with pytest.raises(SystemExit, match="would wrap: code-a"):
        repeating(tmp_path / "over", 2.3)
    assert repeating(tmp_path / "out", 1.5)["pack_epochs"]["code-a"] == 1
    assert manifest_of(tmp_path / "out")["max_epochs"] == 2
    train.main(argv(env, tmp_path / "once", mix="B", shards=shards, steps=steps_to_fill(code, 0.5)))
    assert manifest_of(tmp_path / "once")["max_epochs"] == 1

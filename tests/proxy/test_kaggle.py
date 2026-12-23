import json
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from bda.proxy import kaggle
from bda.proxy.kaggle import Job
from bda.proxy.shards import discover_shards, shard_set_sha256, write_shard
from bda.tokenizer.train_bpe import save, train_raw

pytestmark = pytest.mark.filterwarnings("ignore:pack .* so documents repeat:RuntimeWarning")

REPO = Path(__file__).resolve().parents[2]
TINY = {"n_layer": 2, "d_model": 64, "n_head": 4, "ffn_hidden": 128}
TRAIN_PACKS = {"en-a": ("english", None, 120), "code-a": ("code", None, 120), "fineweb-2.hi": ("indic", None, 80),
               "fineweb-2.bn": ("indic", None, 80)}
EVAL_PACKS = {"en_global": ("english", "en_global", 3), "indic.hi": ("indic", "indic.hi", 3)}
MIX = "name: B0\nlanes: {english: 0.5, code: 0.35, indic: 0.15}\nexact_lane: indic\n"
_WORDS = ["the", "quick", "brown", "fox", "def", "return", "x", "3.14", "{", "}", "আমি", "বাংলায়", "नमस्ते", "दुनिया"]
STEP = 16 * 1024


def make_dataset(root: Path) -> Path:
    """A tiny ``bda-b0-shards``: shards/{train,eval}, tokenizer.json and pools.json."""
    tokenizer = train_raw([" ".join(_WORDS)] * 40, 298, 2)
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    root.mkdir(parents=True, exist_ok=True)
    path = save(tokenizer, root / "tokenizer.json")
    rng, rows, sets = random.Random(1), [], {}
    for split, packs in (("train", TRAIN_PACKS), ("eval", EVAL_PACKS)):
        for name, (lane, slice_name, n_docs) in packs.items():
            docs = [(f"{name}-{i}", f"{split} {name} {i}: " + " ".join(rng.choices(_WORDS, k=rng.randint(3, 30))))
                    for i in range(n_docs)]
            write_shard(docs, path, root / "shards" / split / name, pack_id=name, lane=lane, split=split,
                        source_id=name, lang=None, slice_name=slice_name)
        found = discover_shards(root / "shards", split, kaggle.file_sha256(path))
        sets[split] = shard_set_sha256(found)
        rows += [{"split": split, "name": s.stem.name, "lane": s.lane, "tokens": s.token_count, "docs": s.doc_count,
                  "manifest_sha256": s.manifest_sha256, "licence": "CC-BY-SA-3.0" if s.pack_id == "en_global" else
                  "ODC-By-1.0", "research_only": s.pack_id == "code-a", "status": "amber",
                  "sources": [{"source": s.pack_id, "hf_id": f"org/{s.pack_id}", "revision": "abc123"}]}
                 for s in found]
    (root / "pools.json").write_text(json.dumps(
        {"setup": {"tokenizer_sha256": kaggle.file_sha256(path)}, "shard_set_sha256": sets, "shards": rows}))
    return root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("kaggle") / "bda-b0-shards")


@pytest.fixture(scope="module")
def mix(tmp_path_factory):
    path = tmp_path_factory.mktemp("mix") / "mix.yaml"
    path.write_text(MIX)
    return path


def jobs(mix, *seeds, tokens=100_000_000):
    return [Job("B0", str(mix), seed, tokens) for seed in seeds]


def session(dataset, work, the_jobs, **changes):
    options = {"input_root": dataset, "work": work, "tok_s": 15_000, "max_hours": 2.5, "device": "cpu",
               "model_args": TINY, "poll_s": 0.05} | changes
    return kaggle.run_session(the_jobs, **options)


# --------------------------------------------------------------------------------------------------------- the plan
def test_plan_session_balances_and_refuses_over_budget(mix):
    three = jobs(mix, 1234, 1235, 1236)
    per_job = 100_000_000 / 15_000 / 3600 + 0.1  # 1.95 h
    assert kaggle.estimate_hours(100_000_000, 15_000) == pytest.approx(per_job)
    # two of the three go to one GPU, so one session needs 2 x per_job = 3.90 h
    assert kaggle.plan_session(three, tok_s=15_000, max_hours=2 * per_job) == [[three[0], three[2]], [three[1]]]
    with pytest.raises(ValueError, match="GPU 0"):
        kaggle.plan_session(three, tok_s=15_000, max_hours=2 * per_job - 0.01)
    with pytest.raises(ValueError, match="1.95 h"):
        kaggle.plan_session(three, tok_s=15_000, max_hours=1.0)


@pytest.mark.parametrize("tok_s", [15_000, 30_000])
def test_split_sessions_follows_the_hours(mix, tok_s):
    three = jobs(mix, 1234, 1235, 1236)
    per_job = 100_000_000 / tok_s / 3600 + 0.1
    sessions = kaggle.split_sessions(three, gpus=2, tok_s=tok_s, max_hours=2.5)
    # as many jobs on a GPU as fit in 2.5 h, two GPUs a session
    assert len(sessions) == math.ceil(len(three) / (2 * int(2.5 // per_job)))
    assert sorted(job.seed for plan in sessions for gpu in plan for job in gpu) == [1234, 1235, 1236]
    assert all(len(gpu) * per_job <= 2.5 for plan in sessions for gpu in plan)


# -------------------------------------------------------------------------------------------------------- the inputs
def test_verify_inputs_takes_the_dataset_as_it_is(dataset, mix):
    inputs = kaggle.load_inputs(dataset)
    assert inputs.shards == dataset / "shards" and inputs.tokenizer == dataset / "tokenizer.json"
    record = kaggle.verify_inputs(inputs, [mix])
    assert record == {"train_shards": 4, "eval_shards": 2, "tokenizer_sha256": kaggle.file_sha256(inputs.tokenizer)}


def test_load_inputs_finds_the_dataset_below_the_input_folder(dataset, tmp_path):
    shutil.copytree(dataset, tmp_path / "input" / "bda-b0-shards")
    assert kaggle.load_inputs(tmp_path / "input").shards == tmp_path / "input" / "bda-b0-shards" / "shards"
    with pytest.raises(ValueError, match="pools.json"):
        kaggle.load_inputs(tmp_path / "input" / "bda-b0-shards" / "shards" / "train")


def test_verify_inputs_reads_every_shard_and_asserts_the_pack_list(dataset, mix, tmp_path):
    def copy(name):
        return Path(shutil.copytree(dataset, tmp_path / name))

    def check(folder, mix_path=mix):
        kaggle.verify_inputs(kaggle.load_inputs(folder), [mix_path])

    altered = copy("altered")
    path = altered / "shards" / "train" / "en-a.bin"
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="bin_sha256"):
        check(altered)

    missing = copy("missing")
    for file in (missing / "shards" / "train").glob("fineweb-2.bn.*"):
        file.unlink()
    with pytest.raises(ValueError, match="missing.*fineweb-2.bn"):
        check(missing)

    extra = copy("extra")
    write_shard([("x", "the quick brown fox")], extra / "tokenizer.json", extra / "shards" / "train" / "stray",
                pack_id="stray", lane="english", split="train", source_id="x", lang=None)
    with pytest.raises(ValueError, match="not expected.*stray"):
        check(extra)

    other = copy("tokenizer")
    (other / "tokenizer.json").write_text((other / "tokenizer.json").read_text() + " ")
    with pytest.raises(ValueError, match="tokenizer"):
        check(other)

    pack = tmp_path / "other_mix.yaml"
    pack.write_text(MIX + "packs: {indic: {fineweb-2.ta: 1.0}}\n")
    with pytest.raises(ValueError, match="fineweb-2.ta"):
        check(dataset, pack)


# ------------------------------------------------------------------------------------------- skip, score and resume
def finished_run(run_dir: Path, job: Job, dataset: Path, *, scored=True):
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "arm": job.arm, "seed": job.seed, "total_tokens": job.tokens // STEP * STEP,
        "weights_sha256": kaggle.file_sha256(Path(job.mix)), "model_sha256": "f" * 64,
        "tokenizer_sha256": kaggle.file_sha256(dataset / "tokenizer.json")}))
    if scored:
        (run_dir / "eval").mkdir()
        (run_dir / "eval" / "eval.json").write_text(json.dumps({"model_sha256": "f" * 64}))


def partial_run(run_dir: Path):
    run_dir.mkdir(parents=True)
    (run_dir / "ckpt_500.pt").write_bytes(b"x")


def actions(report):
    return {job["seed"]: job["action"] for job in report["jobs"]}


def test_driver_resumes_partial_and_skips_finished(dataset, mix, tmp_path):
    work = tmp_path / "work"
    the_jobs = jobs(mix, 1234, 1235, 1236, 1237)
    finished_run(work / "runs" / "B0" / "s1234", the_jobs[0], dataset)
    partial_run(work / "runs" / "B0" / "s1235")
    finished_run(work / "runs" / "B0" / "s1237", the_jobs[3], dataset, scored=False)
    (work / "runs" / "B0" / "s1236").mkdir(parents=True)  # killed before its first checkpoint
    (work / "runs" / "B0" / "s1236" / "metrics.jsonl").write_text('{"step": 1}\n')

    report = session(dataset, work, the_jobs, dry_run=True)

    assert actions(report) == {1234: "skip", 1235: "resume", 1236: "train", 1237: "score"}
    by_seed = {job["seed"]: job for job in report["jobs"]}
    assert by_seed[1234]["commands"] == []
    train, score = by_seed[1235]["commands"]
    assert "bda.proxy.train" in train and train[-1] == "--resume"
    assert train[train.index("--out") + 1] == str(work / "runs" / "B0" / "s1235")
    assert "bda.proxy.eval_bpb" in score
    assert "--resume" not in by_seed[1236]["commands"][0]
    [only] = by_seed[1237]["commands"]
    assert "bda.proxy.eval_bpb" in only
    # nothing is written by a dry run
    assert not (work / "session_report.json").exists()


def test_driver_refuses_a_finished_run_of_another_job(dataset, mix, tmp_path):
    finished_run(tmp_path / "work" / "runs" / "B0" / "s1234", jobs(mix, 1234, tokens=10 * STEP)[0], dataset)
    with pytest.raises(ValueError, match="total_tokens"):
        session(dataset, tmp_path / "work", jobs(mix, 1234), dry_run=True)


def test_driver_takes_earlier_runs_from_an_attached_output(dataset, mix, tmp_path):
    inputs = tmp_path / "input"
    shutil.copytree(dataset, inputs / "bda-b0-shards")
    the_jobs = jobs(mix, 1234, 1235, tokens=4 * STEP)
    finished_run(inputs / "last-session" / "runs" / "B0" / "s1234", the_jobs[0], dataset)
    partial_run(inputs / "last-session" / "runs" / "B0" / "s1235")
    work = tmp_path / "work"

    report = session(inputs, work, the_jobs, dry_run=True)
    assert actions(report) == {1234: "skip", 1235: "resume"}
    assert not (work / "runs").exists()

    report = session(inputs, work, the_jobs, tok_s=1.0, max_hours=0.001)  # nothing fits: only the copy happens
    assert (work / "runs" / "B0" / "s1235" / "ckpt_500.pt").exists()  # to be resumed where the run writes
    assert not (work / "runs" / "B0" / "s1234").exists()  # a finished run is not copied, or rerun
    assert [job["status"] for job in report["jobs"]] == ["skipped", "deferred"]


class FakeProcesses:
    """Stands in for the subprocesses and the clock: each command takes ``hours`` and ends with ``code``."""

    def __init__(self, monkeypatch, hours, codes=None):
        self.now, self.hours, self.codes, self.started, self.killed = 0.0, hours, codes or {}, [], []
        monkeypatch.setattr(kaggle, "_now", lambda: self.now)
        monkeypatch.setattr(kaggle, "_sleep", self.sleep)
        monkeypatch.setattr(kaggle, "_start", self.start)

    def sleep(self, seconds):
        self.now += 0.05 * 3600

    def start(self, argv, env, log):
        fake, started = self, self.now
        out = argv[argv.index("--out" if "--out" in argv else "--run") + 1]
        seed = int(Path(out).name[1:])
        kind = "train" if "bda.proxy.train" in argv else "eval"
        self.started.append((kind, seed, env["CUDA_VISIBLE_DEVICES"], round(self.now / 3600, 2)))

        class Process:
            def poll(self):
                if fake.now - started < fake.hours[kind] * 3600:
                    return None
                code = fake.codes.get((kind, seed), 0)
                if code == 0 and kind == "train":
                    Path(out, "run_manifest.json").write_text('{"model_sha256": "m"}')
                if code == 0 and kind == "eval":
                    Path(out, "eval").mkdir(exist_ok=True)
                    Path(out, "eval", "eval.json").write_text('{"model_sha256": "m"}')
                return code

            def kill(self):
                fake.killed.append(seed)

            def wait(self):
                return -9

        return Process()


def test_driver_starts_no_job_that_would_end_after_max_hours(dataset, mix, tmp_path, monkeypatch):
    fake = FakeProcesses(monkeypatch, {"train": 1.8, "eval": 0.1})
    report = session(dataset, tmp_path / "work", jobs(mix, 1234, 1235, 1236))
    assert [job["status"] for job in report["jobs"]] == ["done", "done", "deferred"]
    assert [(kind, seed, gpu) for kind, seed, gpu, _ in fake.started if kind == "train"] == [
        ("train", 1234, "0"), ("train", 1235, "1")]
    assert report["ok"] and fake.killed == []
    saved = json.loads((tmp_path / "work" / "session_report.json").read_text())
    assert [job["status"] for job in saved["jobs"]] == ["done", "done", "deferred"]


def test_a_session_that_can_start_nothing_is_not_ok(dataset, mix, tmp_path, monkeypatch):
    fake = FakeProcesses(monkeypatch, {"train": 1.0, "eval": 0.1})
    report = session(dataset, tmp_path / "work", jobs(mix, 1234, 1235), tok_s=8_000)  # 3.57 h a run, over 2.5
    assert [job["status"] for job in report["jobs"]] == ["deferred", "deferred"]
    assert not report["ok"] and fake.started == []


def test_driver_stops_a_job_still_running_at_max_hours(dataset, mix, tmp_path, monkeypatch):
    fake = FakeProcesses(monkeypatch, {"train": 9.0, "eval": 0.1})  # far slower than tok_s said
    report = session(dataset, tmp_path / "work", jobs(mix, 1234))
    assert report["jobs"][0]["status"] == "stopped" and fake.killed == [1234]
    assert not report["ok"] and report["elapsed_h"] == pytest.approx(2.5, abs=0.1)


def test_driver_reports_a_failed_job_and_runs_the_others(dataset, mix, tmp_path, monkeypatch):
    fake = FakeProcesses(monkeypatch, {"train": 0.5, "eval": 0.1}, {("train", 1234): 1})
    report = session(dataset, tmp_path / "work", jobs(mix, 1234, 1235, 1236), max_hours=4.0)
    assert [job["status"] for job in report["jobs"]] == ["failed", "done", "done"]
    assert not report["ok"] and ("eval", 1234) not in [(kind, seed) for kind, seed, _, _ in fake.started]


def test_driver_cpu_end_to_end(dataset, mix, tmp_path):
    work = tmp_path / "work"
    the_jobs = jobs(mix, 1234, 1235, tokens=32_768)
    report = session(dataset, work, the_jobs, max_hours=1.0, poll_s=0.2)
    assert [job["status"] for job in report["jobs"]] == ["done", "done"], report
    for seed in (1234, 1235):
        run = work / "runs" / "B0" / f"s{seed}"
        manifest = json.loads((run / "run_manifest.json").read_text())
        assert manifest["total_tokens"] == 32_768 and manifest["seed"] == seed
        assert (run / "eval" / "slices.csv").exists()
        assert (work / "logs" / f"B0-s{seed}.log").stat().st_size > 0
    # the same session again does nothing
    again = session(dataset, work, the_jobs, max_hours=1.0)
    assert [(job["action"], job["status"]) for job in again["jobs"]] == [("skip", "skipped")] * 2


# --------------------------------------------------------------------------------------------------------- the probe
def test_probe_runs_every_check_on_cpu(dataset, mix, tmp_path):
    report = kaggle.probe(input_root=dataset, mix=mix, work=tmp_path, device="cpu", gpus=2, max_hours=0.5,
                          model_args=TINY, stop_after=6, total_tokens=40 * 2 * 64, rows=2, seq_len=64, bench_steps=2)
    assert report["ok"], report
    assert len(report["gpus"]) == 2
    for gpu in report["gpus"]:
        assert gpu["errors"] == {}
        assert gpu["segment_mask"]["pass"]
        train = gpu["train"]
        assert train["steps"] == 6 and train["finite_weights"] and train["loss_fell"]
        assert train["skipped_steps"] == 0 and train["scale_trace"] == []
        assert train["tok_s"] > 0 and train["step_s_median"] > 0 and 0 < train["optimizer_share"] < 1
        assert train["peak_mem_gb"] > 0
        assert gpu["newton_schulz"]["matrices"] == 9 and gpu["newton_schulz"]["min_cosine"] > 0.99
        assert gpu["eval"]["slices"] == 2 and gpu["eval"]["seconds"] > 0
        assert gpu["bench"]["tok_per_s"] > 0
    assert report["tok_s_for_batch_2"] == min(g["train"]["tok_s"] for g in report["gpus"])
    saved = json.loads((tmp_path / "kaggle_t4.json").read_text())
    assert saved["tok_s_for_batch_2"] == report["tok_s_for_batch_2"]
    assert not list(tmp_path.rglob("ckpt_*.pt"))  # half a gigabyte each on Kaggle, and nothing reads them again


def test_probe_reports_a_failed_check_instead_of_stopping(dataset, mix, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("\"addmm_cuda\" not implemented for 'BFloat16'")

    monkeypatch.setattr(kaggle, "newton_schulz_compare", broken)
    report = kaggle.probe_worker(input_root=dataset, mix=mix, out=tmp_path, device="cpu", model_args=TINY,
                                 stop_after=4, total_tokens=40 * 2 * 64, rows=2, seq_len=64, bench_steps=1)
    assert "BFloat16" in report["errors"]["newton_schulz"]
    assert report["eval"]["slices"] == 2 and not report["ok"]


# --------------------------------------------------------------------------------------------------- batch 0 staging
def test_stage_dataset_has_exact_contents_and_licence_notices(dataset, tmp_path):
    out = tmp_path / "upload"
    files = kaggle.stage_dataset(out, input_root=dataset, pools=dataset / "pools.json",
                                 metadata=REPO / "experiments" / "B0" / "kaggle" / "dataset-metadata.json")
    shards = [f"shards/{split}/{name}{suffix}" for split, packs in (("train", TRAIN_PACKS), ("eval", EVAL_PACKS))
              for name in packs for suffix in (".bin", ".idx.npy", ".docs.parquet", ".json")]
    expected = sorted([*shards, "tokenizer.json", "pools.json", "LICENCES.md", "dataset-metadata.json"])
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == expected
    assert sorted(files) == expected and all(size > 0 for size in files.values())
    notices = (out / "LICENCES.md").read_text(encoding="utf-8")
    for text in ("research use only", "CC BY-SA", "creativecommons.org/licenses/by-sa/3.0", "Wikipedia contributors",
                 "private", "xLAM", "`en_global`", "org/code-a @ abc123"):
        assert text in notices, text
    kaggle.verify_inputs(kaggle.load_inputs(out), [])
    with pytest.raises(ValueError, match="not empty"):
        kaggle.stage_dataset(out, input_root=dataset, pools=dataset / "pools.json",
                             metadata=REPO / "experiments" / "B0" / "kaggle" / "dataset-metadata.json")


# ----------------------------------------------------------------------------------------------------- kernel files
SCRIPTS = [REPO / "experiments" / "E0" / "kaggle" / "probe.py",
           REPO / "experiments" / "B0" / "kaggle" / "b0_session.py"]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_kernel_metadata_is_private_and_pinned(script):
    meta = json.loads((script.parent / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert (meta["kernel_type"], meta["language"], meta["code_file"]) == ("script", "python", script.name)
    assert meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    dataset_meta = json.loads((REPO / "experiments" / "B0" / "kaggle" / "dataset-metadata.json").read_text())
    assert meta["dataset_sources"] == [dataset_meta["id"]]
    assert meta["id"].split("/")[0] == "KAGGLE_USERNAME" == dataset_meta["id"].split("/")[0]
    assert meta["id"].split("/")[1] == meta["title"]
    assert re.search(r'^COMMIT = "[0-9a-f]{40}"$', script.read_text(), re.MULTILINE)


def bootstrap(script):
    return script.read_text().split("# --- bootstrap ---")[1]


def test_both_kernel_scripts_set_up_the_same_way():
    assert bootstrap(SCRIPTS[0]) == bootstrap(SCRIPTS[1]) and "def setup(" in bootstrap(SCRIPTS[0])


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_kernel_scripts_call_the_driver_with_arguments_it_accepts(script, tmp_path, monkeypatch):
    scope = {"__name__": "kernel_under_test"}
    exec(compile(script.read_text(), str(script), "exec"), scope)  # noqa: S102
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout='{"torch": "2.16.0", "muon": true}\n')

    monkeypatch.setattr(subprocess, "run", run)
    scope["WORK"], scope["CLONE"] = tmp_path, tmp_path / "clone"
    scope["main"]()
    [(argv, kwargs)] = [c for c in calls if "bda.proxy.kaggle" in c[0]]
    args = kaggle.parse_args(argv[argv.index("bda.proxy.kaggle") + 1:])
    assert args.input == "/kaggle/input" and Path(args.work) == tmp_path
    assert kwargs["env"]["BDA_GIT_COMMIT"] == scope["COMMIT"]
    if script.name == "probe.py":
        assert args.probe and args.max_hours == 0.75
    else:
        assert args.jobs == "B0:1234,B0:1235" and args.max_hours == 2.5 and not args.probe


# --------------------------------------------------------------------------------------------------------------- CLI
def test_dry_run_cli_prints_the_sessions_without_home_paths(dataset, tmp_path, monkeypatch, capsys):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    shutil.copytree(dataset, tmp_path / "elsewhere" / "B0")
    (checkout / "data").symlink_to(tmp_path / "elsewhere")  # as in a git worktree that shares the main checkout's data
    (checkout / "experiments" / "B0").mkdir(parents=True)
    (checkout / "experiments" / "B0" / "mix.yaml").write_text(MIX)
    code = kaggle.main(["--dry-run", "--input", "data/B0", "--jobs", "B0:1234,B0:1235,B0:1236", "--tok-s", "15000",
                        "--max-hours", "2.5"])
    out = capsys.readouterr().out
    assert code == 0
    assert "session 1 of 2" in out and "session 2 of 2" in out and "GPU 1" in out
    assert "verified 4 train and 2 eval shards" in out
    assert str(tmp_path) not in out and str(Path.home()) not in out
    assert "--out data/runs/kaggle/runs/B0/s1234 " in out
    assert not (checkout / "data" / "runs").exists()

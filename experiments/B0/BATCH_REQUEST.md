# Batch request: the first Kaggle sessions (approved and run, 24 December 2026)

All three batches ran on 24 December 2026, each with the owner's written yes ([../BUDGET.md](../BUDGET.md)); results are in [NOTES.md](NOTES.md#b0-on-kaggle-t4-measured) and `../E0/calibration.json`. **The text below is the request as written before the runs**: its "not run" and "untested" statements, its estimates and its unticked boxes are of that time. Any new batch needs its own yes. Cost in money: $0 (Kaggle's free T4 × 2).

Every number is tagged `measured`, `published` or `estimate`. All hour figures below are `estimate`s made before any T4 was timed. The Mac has (Task 11, last table), and a Mac (MPS) rate is not a T4 rate.

## The batches

The owner approves **ceilings**: the most a batch can use. Each batch needs its own yes.

| Batch | What | Ceiling to approve | Expected | Outputs | Depends on |
|---|---|---|---|---|---|
| 0 | upload the private dataset `bda-b0-shards`, 0.24 GB `measured` | no GPU hours | – | dataset id | its own yes |
| 1 | E0 probe, both T4s | **1.0 h** (`-t 3600`) | ≤ 0.75 h `estimate` | `kaggle_t4.json` | batch 0; its own yes |
| 2 | B0 × 3 seeds, 100M tokens each, 2 sessions; seed 1236 also repeated on session B's second GPU | **6.0 h** (2 × `-t 10800`) | 2.05–3.90 h `estimate` | 4 run folders (3 seeds and the repeat), about 2.1 GB each `estimate` | batch 1's numbers; its own yes |

Inside those ceilings the driver stops itself earlier (`MAX_HOURS`: 0.75 h for the probe, 2.5 h a session), counted from its own start, after the setup.

**Internet is on in both kernels, for `git clone` and `pip` only**: the session installs this repository at a pinned commit, and `torch==2.16.0` if the image's torch has no Muon (on an image with Python older than 3.12, `uv` also fetches Python 3.12). Nothing else is downloaded, nothing is sent, and no token or secret is in a kernel.

**Preflight.** Before anything is fetched or installed, both kernels stop with a clear message unless `torch.cuda.is_available()`, there are exactly 2 GPUs, both are T4s, a small fp16 matmul is right on each, `/kaggle/working` has at least 8 GB free and Python is 3.10 or newer. The GPU check runs again with the torch the run will use.

## Batch 0: the private dataset

**Setup of the sizes.** What: the folder `--stage-dataset` writes. Data: `data/B0/shards` of `run_pools.sh` (see `results/pools.json`). Tokenizer: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`. Hardware: Apple M6. Date: 2026-12-24. All `measured`.

Total: **244,858,967 bytes in 140 files** (the CLI uploads 139: `dataset-metadata.json` configures the upload and is not a data file).

| Content | Files | What it is |
|---|---:|---|
| `shards/train/` | 16 × 4 | B0's train pools, 110,068,223 tokens: `.bin`, `.idx.npy`, `.docs.parquet`, `.json` |
| `shards/eval/` | 18 × 4 | the held-out slices, 7,485,310 tokens |
| `tokenizer.json` | 1 | the proxy tokenizer, 6,177,357 bytes, **research use only** |
| `pools.json` | 1 | every shard's sha256, licence, sources and revisions |
| `README.md` | 1 | the licences and notices below |
| `dataset-metadata.json` | 1 | slug `bda-b0-shards`, licence `other`, `isPrivate: true` |

Not uploaded: the rest of `data/B0` (3.0 GB in all `measured`, mostly the downloaded Wikipedia and FineWeb-2 parquet files).

- **Privacy: private.** `kaggle datasets create` makes a private dataset unless `-u`/`--public` is given `published` (kaggle CLI 2.2.5 `--help` and source). Never pass it. `create` does not read `isPrivate`; a later `kaggle datasets metadata --update` does, and makes a dataset without it public `published` (the same source), so keep the field.
- **Licences** (per shard in `README.md`):
  - FineWeb, FineWeb-Edu, FineWeb-2, FineMath and peS2o: ODC-By-1.0.
  - Code (`codeparrot/github-code-clean`): each repository's own licence, kept only if MIT, Apache-2.0, BSD, ISC, CC0 or Unlicense.
  - `eval/india_knowledge`: English Wikipedia text, **CC BY-SA 4.0** (also offered under the GFDL). The notice names Wikipedia contributors, links the licence, says what was changed and disclaims warranties. The text is in this private dataset only, never in the public repo.
  - `eval/agentic_json` (xLAM, CC-BY-4.0) and `tokenizer.json`: **research use only**.

Checklist:

- [ ] The owner's written yes for batch 0.
- [ ] The staged `README.md` read once; the folder holds 140 files.
- [ ] No `-u`/`--public`.

```bash
python -m bda.proxy.kaggle --stage-dataset data/kaggle/bda-b0-shards --input data/B0   # local copy only
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/bda-b0-shards/dataset-metadata.json
kaggle datasets create -p data/kaggle/bda-b0-shards --dir-mode zip                     # AFTER the yes
kaggle datasets files <your username>/bda-b0-shards                                    # expect shards/ unpacked
```

`--dir-mode zip` is needed: the CLI skips folders without it. The username goes only into copies under `data/` (git-ignored), never into a commit.

## Batch 1: the E0 probe

`experiments/E0/kaggle/probe.py` runs these on both T4s at once, one process per GPU:

1. **300 real `train.py` steps of B0** (58,466,816 parameters `measured`, vocabulary 65,536, 16 × 1,024 a step, fp16, Muon with Newton-Schulz in fp32, segment masks, the loader): step time, tokens/s, optimizer share, peak memory, skipped steps and GradScaler scale trace, loss at the start and end, finite weights and optimizer state.
2. **Newton-Schulz in bf16 against fp32** on one real gradient of every 2D matrix: cosine, relative difference, time.
3. **Scoring all 18 eval slices**: time.
4. **fp16 segment-mask self-test** on the full model.
5. **`measure_throughput`**, 60 steps: fp32, AdamW only, random tokens, so not comparable with the training rate.

Check 1 stops at step 150, then **resumes to step 300** with `--resume`, as a later session would: checkpoint, both optimizers, GradScaler and CUDA RNG state on a T4 (`resume` in the report: the loss on both sides, any mismatch). It does not show that a resumed GPU run is bit for bit the uninterrupted one.

A check that fails (a dtype or kernel error included) is recorded, `report.json` is written after each check, and the others still run. The bf16 against fp32 comparison is for information (the runs use fp32 where bf16 is emulated): it does not make `ok` false. Read `ok`, `notes` and **`tok_s_for_batch_2`** (the slower GPU's rate over the real steps), which sizes batch 2.

**Hours: ≤ 0.75 `estimate`, ceiling 1.0.** Basis, at 15,000 tok/s a GPU: 300 steps are 4,915,200 tokens, about 6 min; scoring is 10,580,566 forward tokens `measured`, at most 12 min; the 65 bench steps about 1 min; setup and the other checks about 5 min. The driver stops the workers at 0.75 h; `-t 3600` is the ceiling.

Checklist:

- [ ] Batch 0 is done and `kaggle datasets files` shows `shards/`.
- [ ] The owner's written yes for batch 1, ceiling 1.0 h; logged in `BUDGET.md`; weekly GPU quota checked on kaggle.com.
- [ ] The general checklist below.

Run each block below as a script, for example by pasting it into `bash` (start `bash`, paste, then `exit`), not straight into your login shell: `set -euo pipefail` stops at the first failed line, and in an interactive login shell it would close that shell.

```bash
set -euo pipefail
rm -rf data/kaggle/e0-probe && mkdir -p data/kaggle/e0-probe                           # no stale file can be pushed
cp experiments/E0/kaggle/probe.py experiments/E0/kaggle/kernel-metadata.json data/kaggle/e0-probe/
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/e0-probe/kernel-metadata.json
kaggle kernels push -p data/kaggle/e0-probe -t 3600                                    # AFTER the yes
kaggle kernels status <your username>/bda-e0-probe                                    # repeat until it has finished
```

Run only after `kaggle kernels status` reports complete:

```bash
set -euo pipefail
kaggle kernels output <your username>/bda-e0-probe -p data/kaggle/out-probe
```

Then copy `kaggle_t4.json` into `experiments/E0/calibration.json["kaggle_t4"]` (the file exists with `"kaggle_t4": null`, to be filled by batch 1).

## Batch 2: B0 × 3 seeds

Starts only after batch 1's numbers are in, and needs its own yes (ceiling **6.0 h**). **If T4 is under 15,000 tok/s, apply the spec's cut order before any study; under 20,000, warn and propose cuts.**

| Session | GPU 0 | GPU 1 | Hours at 15k tok/s | Hours at 30k tok/s | Driver stops at (`MAX_HOURS`) | Ceiling (`-t`) |
|---|---|---|---:|---:|---:|---:|
| A (`SESSION = "A"`) | seed 1234 | seed 1235 | 1.95 `estimate` | 1.03 `estimate` | 2.5 | 3.0 |
| B (`SESSION = "B"`) | seed 1236 | seed 1236 again (`B0:1236:rep`) | 1.95 `estimate` | 1.03 `estimate` | 2.5 | 3.0 |
| **Total** | | | **3.90** `estimate` | **2.05** `estimate` | **5.0** | **6.0** |

- **Basis:** hours per run = 100,000,000 / tok/s / 3600 + 0.1 (start, checks, checkpoints, scoring). Setup before the driver starts (clone, install, about 5 min a session `estimate`) is not in it.
- At batch 1's 12,985 tok/s `measured` a session is 2.24 h `estimate`, inside `MAX_HOURS`. The two runs of a session are side by side, so the repeat adds no session-hours.
- Each run keeps checkpoints at steps 4,272 (70M tokens) and 5,188 (decay start) and two rolling ones, then scores its slices.
- `TOK_S` is `tok_s_for_batch_2` of batch 1. A job that does not fit `MAX_HOURS` is not started, and what still runs at `MAX_HOURS` is stopped with its checkpoints kept. Raising the cap needs a new yes.
- After the session, read `session_report.json`: the kernel can end normally with a failed run in it (so that Kaggle keeps its output).

**Disk per session.** A finished run folder is about 2.1 GB `estimate` (four checkpoints of 0.47 GB, one of them measured on the Mac at 467,821,003 bytes, and `model.pt`), about 2.6 GB at the peak of a save. With `/kaggle/working` at about 20 GB `estimate` (Kaggle's limit, not checked against its documents here), about **9 run folders fit** (2 being written and 7 finished). A session trains at most 2 (5.2 GB at the peak). A session that goes on from earlier ones also copies their run folders into its output, finished ones too: all three runs are about 6.3 GB `estimate`.

**Noise.** On the Mac (MPS, 10M tokens, one pair), two runs of one seed ended 0.019 bpb apart pooled and up to 0.23 on one slice (`indic.kn`), with 14 of 18 slices further apart than δ's 0.005 floor (`measured`, `NOTES.md`). T4 at 100M is untested. δ from the three seeds includes this noise; if T4 is similar, δ may be well above the floor on some slices, and three seeds estimate it loosely.

**The repeat (the owner chose this option).** Session B trains seed 1236 twice at once, one run a GPU: `runs/B0/s1236` and the replica `runs/B0/s1236-rep`, whose manifest says `"replica": "rep"`. Their difference is one measurement of T4 run-to-run noise at this size. The repeat's folder stays out of the δ set: δ is one run per seed, 1234, 1235 and 1236, and `analyze` leaves a replica out wherever it finds one.

Checklist:

- [ ] `kaggle_t4.json` has `ok: true`; its `notes` are read and its `tok_s_for_batch_2` noted.
- [ ] The owner's written yes for batch 2, ceiling 6.0 h; logged in `BUDGET.md`; weekly GPU quota checked.
- [ ] B0 is posted as frozen on issue #7 (below).
- [ ] The general checklist below.

A kernel push takes no argument or environment variable, so the session is set in a **copy** of the script, one clean folder per session. The only file edited is `b0_session.py` in that folder; `experiments/` stays untouched.

Run the four blocks in order, each on its own.

```bash
# 1. session A (seeds 1234, 1235)
set -euo pipefail
rm -rf data/kaggle/b0-A && mkdir -p data/kaggle/b0-A
cp experiments/B0/kaggle/b0_session.py experiments/B0/kaggle/kernel-metadata.json data/kaggle/b0-A/
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/b0-A/kernel-metadata.json
sed -i '' 's/^TOK_S = 15_000 /TOK_S = <tok_s_for_batch_2> /' data/kaggle/b0-A/b0_session.py
grep -E '^(SESSION|TOK_S)' data/kaggle/b0-A/b0_session.py                              # SESSION = "A", the new TOK_S
kaggle kernels push -p data/kaggle/b0-A -t 10800                                       # AFTER the yes
kaggle kernels status <your username>/bda-b0-session                                   # repeat until it has finished
```

Then, once A has finished, **download A's output BEFORE pushing B** (B is a new version of the same kernel):

```bash
# 2. download A's output
set -euo pipefail
kaggle kernels output <your username>/bda-b0-session -p data/kaggle/out-b0-A
```

Only after that download has succeeded:

**Session B's folder is built fresh from `main`, not copied from A's.** A's folder holds the pin session A runs (`8acd378`) and its old seed list: pushed as B it would train seed 1236 once, with no repeat and no error. If session A dies, push A's own folder again; do not rebuild it from `main`.

```bash
# 3. session B (seed 1236 and its repeat), from main
set -euo pipefail
git switch main && git pull --ff-only
rm -rf data/kaggle/b0-B && mkdir -p data/kaggle/b0-B
cp experiments/B0/kaggle/b0_session.py experiments/B0/kaggle/kernel-metadata.json data/kaggle/b0-B/
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/b0-B/kernel-metadata.json
sed -i '' 's/^SESSION = "A"$/SESSION = "B"/' data/kaggle/b0-B/b0_session.py
sed -i '' 's/^TOK_S = 15_000 /TOK_S = 12_985 /' data/kaggle/b0-B/b0_session.py
grep -E '^(COMMIT|SESSION|TOK_S|JOBS)' data/kaggle/b0-B/b0_session.py                  # the new pin, "B", 12_985, B0:1236 and B0:1236:rep
kaggle kernels push -p data/kaggle/b0-B -t 10800
kaggle kernels status <your username>/bda-b0-session                                   # repeat until it has finished
```

Run only after `kaggle kernels status` reports complete:

```bash
# 4. download B's output
set -euo pipefail
kaggle kernels output <your username>/bda-b0-session -p data/kaggle/out-b0-B
```

**If a session dies:** save its output as a private dataset (or attach it in `kernel_sources`), add it to `dataset_sources` in that session's `kernel-metadata.json` and push the same folder again (the `kaggle kernels push` line only: its block rebuilds the folder); more than one earlier output may be attached. For each run the furthest is taken (finished, else trained, else the newest checkpoint) and copied into `/kaggle/working`: a finished run is not run again, one with checkpoints is resumed with `--resume`, one killed before its first checkpoint starts again. The session's last line says if a job was deferred. A re-run uses hours beyond the estimate: it needs its own yes once the 6.0 h would be passed.

**After batch 2**, on the Mac:

1. Keep the three run folders of the seeds as a private dataset version, for E11 and E18 to branch from.
2. Gather those three under `data/runs/B0`, where steps 3 and 4 read them. The repeat (`s1236-rep`) stays in `data/kaggle/out-b0-B`, where step 5 reads it:

   ```bash
   set -euo pipefail
   mkdir -p data/runs/B0
   cp -R data/kaggle/out-b0-A/runs/B0/s1234 data/kaggle/out-b0-A/runs/B0/s1235 data/kaggle/out-b0-B/runs/B0/s1236 data/runs/B0/
   ls data/runs/B0                                                                     # expect s1234 s1235 s1236
   ```

3. Copy each `run_manifest.json` to `experiments/M4/runs/b0-s<seed>.json` and run `python -m bda.proxy.check_study experiments` (CI runs it too).
4. `python -m bda.proxy.analyze --runs-dir data/runs/B0 --baseline B0 --fix-delta --out experiments/B0/results/delta.json`
5. The run-to-run noise, seed 1236 against its repeat (replica minus run, bpb per slice and pooled):

   ```bash
   python -m bda.proxy.analyze --repeat-diff --runs-dir data/kaggle/out-b0-B/runs --arm B0 --seed 1236 \
       --out experiments/B0/results/repeat_diff.json
   ```

   It refuses two runs that differ in device, precision, torch, code or shard sets, and says if either was resumed. One pair is one sample of the noise, not its spread.

## Measured on the Mac (Task 11), and what batch 1 still has to measure

**Setup of the Mac rows.** `measured`: proxy LM, 58,466,816 parameters, vocabulary 65,536; B0 mix sha256 988226e72a429b08cb34c024ebd7f4b7f17cda120bcb74ac9a1d100bf2f640e7; train shard set sha256 aa44390f2025c2ea69906f778569b07367214df963e4bcc4945cf4509e2d28fc; eval shard set sha256 82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95; tokenizer sha256 bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3; seed 1234; 9,994,240 tokens (610 steps of 16 x 1024), warmup 30, decay from step 518; Apple M6, 32 GB, on mains power (read when this was written); bf16 (Newton-Schulz bf16), torch 2.16.0; code 379ebce191; 2026-12-24 (UTC); steps 21–610; MPS, not CUDA; the machine was in normal desktop use. From `bash experiments/B0/smoke_mac.sh` (the smoke run passed, `results/smoke_mac.json`).

| Quantity | Value | Tag, source |
|---|---|---|
| Mac MPS real-step tok/s at 64K (loader, masks, Muon) | 8,407 | `measured`, `experiments/E0/results/mps_realstep_65536.json` |
| Mac MPS peak driver memory in that run | 10.0 GiB | `measured`, the same |
| Mac MPS final loss, uninterrupted against resumed from step 500 | 5.79240 against 5.79201 | `measured`, `results/resume_check.json` |
| T4 tok/s a GPU | 15,000 assumed (30,000 as the other case) | `estimate`; batch 1 measures it (`kaggle_t4.json`) |
| Hours per 100M run on a T4 | 1.95 (at 15,000); 1.03 (at 30,000) | `estimate`; batch 1 |

For scale only: a T4 at the Mac's real-step rate would need 3.40 h a run `estimate`, over the 2.5 h cap, and nothing would start.

## General checklist, before any kernel push

- [x] Task 11 (Mac smoke and resume check) has passed: `results/smoke_mac.json`.
- [x] Session A runs the pin `8acd378`. Session B runs `fe48b5524c54b74628723ccea2439567b798cee1`, on `main` on GitHub (`git merge-base --is-ancestor`, against `origin/main`). Between the two, `mixture.py`, `model.py`, `muon.py`, `shards.py`, `eval_bpb.py`, the mix and `pools.json` are unchanged; `train.py` adds only `--replica` and its manifest field; `kaggle.py`, `analyze.py` and `check_study.py` carry the replica bookkeeping; `smoke.py` is the Mac smoke run's. So δ's seeds come from two commits (1234 and 1235 from `8acd378`, 1236 from the new pin), and the setup line of `delta.json` names both; training was checked bit for bit identical between the two on CPU.
- [ ] Before batch 2: B0 is posted as frozen on issue #7. Text:

  > B0 is frozen before any run: `experiments/B0/mix.yaml` (sha256 `988226e72a429b08cb34c024ebd7f4b7f17cda120bcb74ac9a1d100bf2f640e7`): English web 55 / code 15 / math-STEM 15 / Indic 15. The Indic share is exact in every batch and split over 12 languages by E4's alpha 0.3 shares; math-STEM is half FineMath, half peS2o. The noise band δ is defined per eval slice as max(0.005 bits per byte, 2 × the sample SD over B0's 3 seeds), and is fixed from B0 before any arm is read. E6's arm pools come in the next plan.

## Not verified (no Kaggle call was made)

- `machine_shape: NvidiaTeslaT4` gives T4 × 2: from the kaggle CLI 2.2.5 help text `published`, not from a run.
- The zipped folders arrive unpacked. If `shards/` is missing, the driver stops within seconds.
- The image's Python and torch. The script installs `torch==2.16.0` if Muon is missing, and builds a Python 3.12 environment if the image is older; both paths are untested.
- Kaggle keeps the output of a session that failed or hit its time limit.
- fp16, the fp32 Newton-Schulz path and a resume on a real T4: the probe covers all three, except that a resumed run is not compared with an uninterrupted one.

## Dry runs on the Mac (2026-12-24, nothing written or uploaded)

The hours are the estimate at the assumed rate, not a measurement. Both runs read all 34 shards with `verify_shard` and matched the committed `pools.json`.

`python -m bda.proxy.kaggle --dry-run --input data/B0 --jobs B0:1234,B0:1235,B0:1236 --tok-s 15000 --max-hours 2.5`

```text
verified 16 train and 18 eval shards against experiments/B0/results/pools.json; tokenizer sha256 bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3
session 1 of 2 (15000 tok/s a GPU, at most 2.5 h):
  GPU 0: B0 seed 1234 (train): 1.95 h [estimate]
  GPU 1: B0 seed 1235 (train): 1.95 h [estimate]
session 2 of 2 (15000 tok/s a GPU, at most 2.5 h):
  GPU 0: B0 seed 1236 (train): 1.95 h [estimate]
  GPU 1: idle: 0.00 h [estimate]
  $ python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards --seed 1234 --tokens 100000000 --device cuda --out data/runs/kaggle/runs/B0/s1234 --tokenizer data/E4b/tok/S1_64k/tokenizer_65536.json
  $ python -m bda.proxy.eval_bpb --run data/runs/kaggle/runs/B0/s1234 --eval-shards data/B0/shards --device cuda
  $ python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards --seed 1235 --tokens 100000000 --device cuda --out data/runs/kaggle/runs/B0/s1235 --tokenizer data/E4b/tok/S1_64k/tokenizer_65536.json
  $ python -m bda.proxy.eval_bpb --run data/runs/kaggle/runs/B0/s1235 --eval-shards data/B0/shards --device cuda
  $ python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards --seed 1236 --tokens 100000000 --device cuda --out data/runs/kaggle/runs/B0/s1236 --tokenizer data/E4b/tok/S1_64k/tokenizer_65536.json
  $ python -m bda.proxy.eval_bpb --run data/runs/kaggle/runs/B0/s1236 --eval-shards data/B0/shards --device cuda
```

The same with `--tok-s 30000`. At this rate all three runs fit **one** session (GPU 0 takes two, 2.05 h); `b0_session.py` still runs them as A and B, which costs the same GPU-hours and one more setup.

```text
verified 16 train and 18 eval shards against experiments/B0/results/pools.json; tokenizer sha256 bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3
session 1 of 1 (30000 tok/s a GPU, at most 2.5 h):
  GPU 0: B0 seed 1234 (train), B0 seed 1236 (train): 2.05 h [estimate]
  GPU 1: B0 seed 1235 (train): 1.03 h [estimate]
  $ python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards --seed 1234 --tokens 100000000 --device cuda --out data/runs/kaggle/runs/B0/s1234 --tokenizer data/E4b/tok/S1_64k/tokenizer_65536.json
  $ python -m bda.proxy.eval_bpb --run data/runs/kaggle/runs/B0/s1234 --eval-shards data/B0/shards --device cuda
  $ python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards --seed 1235 --tokens 100000000 --device cuda --out data/runs/kaggle/runs/B0/s1235 --tokenizer data/E4b/tok/S1_64k/tokenizer_65536.json
  $ python -m bda.proxy.eval_bpb --run data/runs/kaggle/runs/B0/s1235 --eval-shards data/B0/shards --device cuda
  $ python -m bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards --seed 1236 --tokens 100000000 --device cuda --out data/runs/kaggle/runs/B0/s1236 --tokenizer data/E4b/tok/S1_64k/tokenizer_65536.json
  $ python -m bda.proxy.eval_bpb --run data/runs/kaggle/runs/B0/s1236 --eval-shards data/B0/shards --device cuda
```

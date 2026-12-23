# Batch request: the first Kaggle sessions (prepared, not run)

Nothing below has run. No dataset has been uploaded and no kernel pushed. **Each batch needs the owner's written yes**, and is logged in [../BUDGET.md](../BUDGET.md) before it is launched. Cost in money: $0 (Kaggle's free T4 × 2).

Every number is tagged `measured`, `published` or `estimate`. All hour figures are `estimate`: the Mac real-step run (Task 11) has not run, and no T4 has been timed.

## The batches

| Batch | What | Session-hours | Outputs | Depends on |
|---|---|---|---|---|
| 0 | upload the private dataset `bda-b0-shards`, 0.24 GB `measured` | none | dataset id | owner's yes |
| 1 | E0 probe, both T4s | ≤ 0.75 `estimate` | `kaggle_t4.json` | batch 0 |
| 2 | B0 × 3 seeds, 100M tokens each, 2 sessions | ≤ 4.0 in all `estimate` (cap 5.0) | 3 run folders, about 2.1 GB each `estimate` | batch 1's numbers |

## Batch 0: the private dataset

**Setup of the sizes.** What: the folder `--stage-dataset` writes. Data: `data/B0/shards` of `run_pools.sh` (see `results/pools.json`). Tokenizer: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`. Hardware: Apple M6. Date: 2026-12-24. All `measured`.

Total: **244,858,763 bytes in 140 files** (the CLI uploads 139: `dataset-metadata.json` configures the upload and is not a data file).

| Content | Files | What it is |
|---|---:|---|
| `shards/train/` | 16 × 4 | B0's train pools, 110,068,223 tokens: `.bin`, `.idx.npy`, `.docs.parquet`, `.json` |
| `shards/eval/` | 18 × 4 | the held-out slices, 7,485,310 tokens |
| `tokenizer.json` | 1 | the proxy tokenizer, 6,177,357 bytes, **research use only** |
| `pools.json` | 1 | every shard's sha256, licence, sources and revisions |
| `LICENCES.md` | 1 | the notices below |
| `dataset-metadata.json` | 1 | slug `bda-b0-shards`, licence `other` |

Not uploaded: the rest of `data/B0` (3.0 GB in all `measured`, mostly the downloaded Wikipedia and FineWeb-2 parquet files).

- **Privacy: private.** `kaggle datasets create` makes a private dataset unless `-u`/`--public` is given `published` (kaggle CLI 2.2.5 `--help` and source). Never pass it.
- **Licences** (per shard in `LICENCES.md`):
  - FineWeb, FineWeb-Edu, FineWeb-2, FineMath and peS2o: ODC-By-1.0.
  - Code (`codeparrot/github-code-clean`): each repository's own licence, kept only if MIT, Apache-2.0, BSD, ISC, CC0 or Unlicense.
  - `eval/india_knowledge`: English Wikipedia text, **CC BY-SA** (recorded as 3.0). The notice names Wikipedia contributors, links the licence and says what was changed. The text is in this private dataset only, never in the public repo.
  - `eval/agentic_json` (xLAM, CC-BY-4.0) and `tokenizer.json`: **research use only**.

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

A check that fails (a dtype or kernel error included) is recorded in `kaggle_t4.json` and the others still run. Read `ok`, `notes` and **`tok_s_for_batch_2`** (the slower GPU's rate over the real steps), which sizes batch 2.

**Hours: ≤ 0.75 `estimate`.** Basis, at 15,000 tok/s a GPU: 300 steps are 4,915,200 tokens, about 6 min; scoring is 10,580,566 forward tokens `measured`, at most 12 min; the 65 bench steps about 1 min; setup and the other checks about 5 min. The driver stops the workers at 0.75 h; `-t` is the backstop.

```bash
mkdir -p data/kaggle && cp -r experiments/E0/kaggle data/kaggle/e0-probe
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/e0-probe/kernel-metadata.json
kaggle kernels push -p data/kaggle/e0-probe -t 3600                                    # AFTER the yes
kaggle kernels status <your username>/bda-e0-probe
kaggle kernels output <your username>/bda-e0-probe -p data/kaggle/out-probe
```

Then copy `kaggle_t4.json` into `experiments/E0/calibration.json["kaggle_t4"]` (Task 11 creates that file).

## Batch 2: B0 × 3 seeds

Starts only after batch 1's numbers are in, and needs its own yes. **If T4 is under 15,000 tok/s, apply the spec's cut order before any study; under 20,000, warn and propose cuts.**

| Session | GPU 0 | GPU 1 | Hours at 15k tok/s | Hours at 30k tok/s | Cap (`MAX_HOURS`) |
|---|---|---|---:|---:|---:|
| A (`SESSION = "A"`) | seed 1234 | seed 1235 | 1.95 `estimate` | 1.03 `estimate` | 2.5 |
| B (`SESSION = "B"`) | seed 1236 | idle | 1.95 `estimate` | 1.03 `estimate` | 2.5 |
| **Total** | | | **3.90** `estimate` | **2.05** `estimate` | **5.0** |

- **Basis:** hours per run = 100,000,000 / tok/s / 3600 + 0.1 (start, checks, checkpoints, scoring). Setup before the driver starts (clone, install, about 5 min a session `estimate`) is not in it.
- Each run keeps checkpoints at steps 4,272 (70M tokens) and 5,188 (decay start) and two rolling ones, then scores its slices.
- Set `TOK_S` in `b0_session.py` to `tok_s_for_batch_2`. A job that does not fit `MAX_HOURS` is not started, and what still runs at `MAX_HOURS` is stopped with its checkpoints kept. Raising the cap needs a new yes.
- After the session, read `session_report.json`: the kernel can end normally with a failed run in it (so that Kaggle keeps its output).

**Disk per session.** A finished run folder is about 2.1 GB `estimate` (four checkpoints of 0.47 GB, one of them measured on the Mac at 467,821,003 bytes, and `model.pt`), about 2.6 GB at the peak of a save. With `/kaggle/working` at about 20 GB `estimate` (Kaggle's limit, not checked against its documents here), about **9 run folders fit** (2 being written and 7 finished). A session here writes at most 2: 5.2 GB at the peak.

```bash
cp -r experiments/B0/kaggle data/kaggle/b0
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/b0/kernel-metadata.json
kaggle kernels push -p data/kaggle/b0 -t 10800                                         # AFTER the yes; then SESSION = "B"
kaggle kernels output <your username>/bda-b0-session -p data/kaggle/out-b0-A
```

**If a session dies:** save its output as a private dataset (or attach it in `kernel_sources`), add it to `dataset_sources` and push the same `SESSION` again. A run with `run_manifest.json` and scores is skipped; one with checkpoints is copied into `/kaggle/working` and resumed with `--resume`; one killed before its first checkpoint starts again.

**After batch 2**, on the Mac:

1. Keep the three run folders as a private dataset version, for E11 and E18 to branch from.
2. Copy each `run_manifest.json` to `experiments/M4/runs/b0-s<seed>.json` and run `python -m bda.proxy.check_study experiments` (CI runs it too).
3. `python -m bda.proxy.analyze --runs-dir data/runs/B0 --baseline B0 --fix-delta --out experiments/B0/results/delta.json`

## To be refreshed from Task 11's measured throughput

| Quantity | Value | Will come from |
|---|---|---|
| Mac MPS real-step tok/s at 64K (loader, masks, Muon) | not measured yet | `experiments/E0/results/mps_realstep_65536.json` |
| Mac peak memory in that run | not measured yet | the same |
| Final loss, uninterrupted against resumed (MPS) | not measured yet | `resume_check.json` |
| T4 tok/s a GPU | not measured yet | batch 1, `kaggle_t4.json` |
| Hours per 100M run on a T4 | not measured yet | batch 1 |

For scale only: the Mac bench, an upper bound without loader, masks or Muon, is 8,841 tok/s at 64K `measured` (`experiments/E0/NOTES.md`). A T4 at that rate would need 3.24 h a run `estimate`, over the 2.5 h cap, and nothing would start.

## Before batch 1: checklist

- [ ] The owner's written yes; hours logged in `BUDGET.md`; weekly GPU quota checked on kaggle.com.
- [ ] Task 11 (Mac smoke and resume check) has passed.
- [ ] The branch is pushed, so that the pinned commit `be7cd87` exists on GitHub. `git diff be7cd87 -- src experiments/B0/mix.yaml experiments/B0/results/pools.json` is empty; after any change there, move `COMMIT` in both kernel scripts.
- [ ] B0 is posted as frozen on issue #7, before any run. Text:

  > B0 is frozen before any run: `experiments/B0/mix.yaml` (sha256 `988226e72a429b08cb34c024ebd7f4b7f17cda120bcb74ac9a1d100bf2f640e7`): English web 55 / code 15 / math-STEM 15 / Indic 15. The Indic share is exact in every batch and split over 12 languages by E4's alpha 0.3 shares; math-STEM is half FineMath, half peS2o. The noise band δ is defined per eval slice as max(0.005 bits per byte, 2 × the sample SD over B0's 3 seeds), and is fixed from B0 before any arm is read. E6's arm pools come in the next plan.

## Not verified (no Kaggle call was made)

- `machine_shape: NvidiaTeslaT4` gives T4 × 2: from the kaggle CLI 2.2.5 help text `published`, not from a run.
- The zipped folders arrive unpacked. If `shards/` is missing, the driver stops within seconds.
- The image's Python and torch. The script installs `torch==2.16.0` if Muon is missing, and builds a Python 3.12 environment if the image is older; both paths are untested.
- Kaggle keeps the output of a session that failed or hit its time limit.
- fp16, the fp32 Newton-Schulz path and a resume on a real T4: the probe covers the first two, not a resume.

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

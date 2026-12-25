# Batch request: E6 source ablations on Kaggle T4 (prepared, not run)

**Nothing here has been run, pushed or uploaded.** Each batch below needs the owner's own written yes, with its expected session-hours and its ceiling, and is logged in [../BUDGET.md](../BUDGET.md) before anything is pushed. Cost in money: $0 (Kaggle's free T4 × 2).

## Setup of the hours

Every hour is an `estimate`. What: proxy LM, 58,466,816 parameters, 100M tokens a run, fp16 with Muon's Newton–Schulz in fp32 (the speed lever was declined, so this is B0's setup). Data: the E6 `pools.json`. Tokenizer: sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`. Hardware: Tesla T4 × 2, torch 2.11.0+cu130 (B0's). Rate: 12,985 tok/s a GPU `measured` (E0). Date: 2026-12-25.

- A run: 100,000,000 / 12,985 / 3600 + 0.1 (start, checks, checkpoints, scoring) + 2 × 0.02 (its two curve points; E0 scored 9,000 documents in 320–350 s `measured`, a point scores 1,800) = **2.28 h**.
- A session: two runs side by side, plus 0.1 h of setup = **2.38 h**. The driver stops itself at `MAX_HOURS` = 2.7 h (setup not counted); each push has the ceiling `-t 10800` (3.0 h).
- The pilot also scores the curve points of B0's three seeds (6 points, after the two training runs): 2.46 h.

**Margin under the cap.** The slowest T4 measured trained at 12,422 tok/s `measured` (B0 seed 1234's mean). At that rate a run and its curve points take 2.38 h of driver time `estimate`, and the pilot's GPU that also scores two B0 seeds 2.46 h. 2.7 h still holds both training runs and their curve points on a GPU about 11% slower than that (2.65 h `estimate`); the pilot's last B0 run's points would then be `deferred`, and nothing of them is lost. With the setup it is 2.8 h, under the 3.0 h of `-t 10800`.

**At the cap** the driver kills what still runs and marks it `stopped`; the kernel ends normally, so its output is kept. A checkpoint is written every 500 steps, so at most about 11 minutes of training are lost a run (500 steps at 12,422 tok/s `estimate`). The run is resumed by pushing the session again **with that output attached** ("Any re-push", below).

## The batches

| Batch | What | Sessions | Expected session-h | Ceiling to approve | Week |
|---|---|---:|---:|---:|---|
| E6-0 | upload the private dataset `bda-e6-shards` (about 0.55 GB: B0's 0.24 GB and the arms) | – | 0 | 0 | 1 (23–29 Dec) |
| E6-1 pilot | `E6-sangraha-verified`, seeds 1234 and 1235; B0's curve points | 1 | 2.5 | 3.0 | 1 |
| E6-2 | the other six Indic-web arms × seeds 1234, 1235 | 6 | 14.3 | 18.0 | 2 (30 Dec–5 Jan) |
| E6-3 | the other seven arms × seeds 1234, 1235 | 7 | 16.7 | 21.0 | 3 (6–12 Jan) |
| E6-4 | seed 1236 of the top 5 | 3 | 7.1 | 9.0 | 3–4 (6–19 Jan) |

No speed-lever batches (the plan's L-1 and L-2): the owner declined the lever.

Sessions (the kernel's `JOBS`; one arm a session, both its seeds side by side):

| Batch | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| E6-1 | sangraha-verified | | | | | | |
| E6-2 | sangraha-synthetic | indiccorp-v2 | madlad-400 | hplt-3 | nemotron-indic-specialized | wikipedia | |
| E6-3 | sansad-debates | lok-sabha-qa | supreme-court-judgments | pralekha | pmindia | wikisource-indic | indian-english-slice |
| E6-4 | top 1 and 2 | top 3 and 4 | top 5 | | | | |

If the pool build marks an arm `supply_limited` it has no mix: take it out of `ARMS` in `e6_session.py` before the pin, and re-count its batch.

**Gates.** Each row is approved on its own, after the row above has landed and been read.

- **E6-2 only after the pilot passes:** both runs `done`; `python -m bda.proxy.check_study experiments` passes with the pilot's manifests in `experiments/E6/runs/`; the `e6.sangraha-verified` lane share in `composition.jsonl` is 0.100 ± 0.002 over the run; no arm pack wrapped (`pack_epochs` 0); `analyze --delta` runs end to end.
- **E6-4 only while the budget re-walk still holds cut 4** (`python -m bda.proxy.budget … --used <actual so far>`); if it does not, propose cut 4 instead. The top 5 come from `results/top5.json`; read its `missing_arms` first (built arms that have not run are not ranked).

## Before E6-1

- [ ] The pools are built (`experiments/E6/run_pools.sh`); `arms/*.yaml` and `results/pools.json` are committed.
- [ ] The frozen E6 text ([frozen.md](frozen.md): arms, target slices, mix arithmetic, seeds, δ, the rule) is posted on issue #7.
- [ ] The kernel is pinned (below).
- [ ] The dry runs below pass; their output is recorded here.

### The pin

`e6_session.py` ships with `COMMIT` as 40 zeros, a placeholder it refuses to run on. At PR time set it to the commit that holds the E6 driver, the arm mixes and `results/pools.json` (commit those, then commit the pin), and merge the PR with a **merge commit** so that the pin is on `main`. After any later change to `src/` or to a mix, move the pin. Before every push:

```bash
set -euo pipefail
git switch main && git pull --ff-only
PIN=$(sed -n 's/^COMMIT = "\([0-9a-f]\{40\}\)".*/\1/p' experiments/E6/kaggle/e6_session.py)
git merge-base --is-ancestor "$PIN" origin/main
BDA_RELEASE=1 .venv/bin/pytest -q tests/proxy/test_kaggle.py -k e6_pin
```

The last line fails on the placeholder, on a pin that is not in the history, and on a pinned commit without the driver's E6 flags, the mixes or `pools.json`.

### Dry runs on the Mac (not run yet: they need `data/E6`)

Nothing is written and nothing uploaded. Expected: one pair of runs a session, every session ≤ 2.7 h, no `REFUSED` line (the command exits 1 if a mix would wrap a pack).

```bash
dry() {
  .venv/bin/python -m bda.proxy.kaggle --dry-run --input data/E6 --mix-dir experiments/E6/arms \
    --tok-s 12985 --max-hours 2.7 --curve-steps 4272,5188 --prune-after-score --jobs "$@"
}
pairs() { for arm in "$@"; do printf 'E6-%s:1234,E6-%s:1235,' "$arm" "$arm"; done | sed 's/,$//'; }
dry "$(pairs sangraha-verified)" --score-checkpoints data/runs/B0          # E6-1
dry "$(pairs sangraha-synthetic indiccorp-v2 madlad-400 hplt-3 nemotron-indic-specialized wikipedia)"       # E6-2
dry "$(pairs sansad-debates lok-sabha-qa supreme-court-judgments pralekha pmindia wikisource-indic indian-english-slice)"  # E6-3
```

## E6-0: the private dataset

```bash
python -m bda.proxy.kaggle --stage-dataset data/kaggle/bda-e6-shards --input data/E6 --mix-dir experiments/E6/arms
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/bda-e6-shards/dataset-metadata.json
kaggle datasets create -p data/kaggle/bda-e6-shards --dir-mode zip                     # AFTER the yes
kaggle datasets files <your username>/bda-e6-shards                                    # expect shards/ unpacked
```

The first command copies locally only. It reads every shard whole, and writes four files a shard of `pools.json` (34 of B0's and the arms') plus `tokenizer.json`, `pools.json`, `README.md` and `dataset-metadata.json`; it raises on any other count. Expected: under 0.6 GB `estimate`.

- **Privacy: private.** Never pass `-u`/`--public`, and keep `isPrivate` (see [../B0/BATCH_REQUEST.md](../B0/BATCH_REQUEST.md)).
- **Licences**, per shard in the staged `README.md`, with CC BY-SA notices for the Wikipedia and Wikisource shards and amber notes for HPLT and Nemotron. `tokenizer.json` is research use only. The text is in this private dataset only, never in the public repo.

Checklist:

- [ ] The owner's written yes for E6-0; `df -h` shows at least 15 GiB free.
- [ ] The staged `README.md` read once.

## A session (E6-1 to E6-4)

A kernel push takes no argument, so the batch and the session are set in a **copy** of the script, one clean folder per session, always built from `main`. Checklist, per batch:

- [ ] The owner's written yes for this batch, with its ceiling; logged in `BUDGET.md`; weekly GPU quota read on kaggle.com.
- [ ] The pin check above passes.

**E6-1, the pilot.** It attaches B0's runs (`bda-b0-runs`, private: seeds 1234, 1235 and 1236 with their checkpoints) as a second dataset, for B0's own curve. No other batch does.

```bash
set -euo pipefail
OUT=data/kaggle/e6-E6-1-A
rm -rf "$OUT" && mkdir -p "$OUT"
cp experiments/E6/kaggle/e6_session.py experiments/E6/kaggle/kernel-metadata.json "$OUT/"
sed -i '' 's|"KAGGLE_USERNAME/bda-e6-shards"|"KAGGLE_USERNAME/bda-e6-shards", "KAGGLE_USERNAME/bda-b0-runs"|' "$OUT/kernel-metadata.json"
sed -i '' 's/KAGGLE_USERNAME/<your username>/g' "$OUT/kernel-metadata.json"
grep -E '^(COMMIT|BATCH|SESSION)' "$OUT/e6_session.py"                                  # the pin, "E6-1", "A"
kaggle kernels push -p "$OUT" -t 10800                                                 # AFTER the yes
kaggle kernels status <your username>/bda-e6-session                                   # repeat until it has finished
```

**E6-2 and E6-3**, one push per session (here E6-2 session B; change both letters and the batch for the others):

```bash
set -euo pipefail
OUT=data/kaggle/e6-E6-2-B
rm -rf "$OUT" && mkdir -p "$OUT"
cp experiments/E6/kaggle/e6_session.py experiments/E6/kaggle/kernel-metadata.json "$OUT/"
sed -i '' 's/KAGGLE_USERNAME/<your username>/g' "$OUT/kernel-metadata.json"
sed -i '' 's/^BATCH = "E6-1"/BATCH = "E6-2"/; s/^SESSION = "A"/SESSION = "B"/' "$OUT/e6_session.py"
grep -E '^(COMMIT|BATCH|SESSION)' "$OUT/e6_session.py"
kaggle kernels push -p "$OUT" -t 10800                                                 # AFTER the yes
kaggle kernels status <your username>/bda-e6-session
```

**E6-4** also sets the five arms of `results/top5.json`, in its order:

```bash
sed -i '' 's/^BATCH = "E6-1"/BATCH = "E6-4"/; s/^TOP5 = ()/TOP5 = ("E6-<1>", "E6-<2>", "E6-<3>", "E6-<4>", "E6-<5>")/' "$OUT/e6_session.py"
```

**Download each session's output before pushing the next** (a push is a new version of the same kernel), after `df -h` (about 0.5 GB a session `estimate`: two `model.pt` of 0.23 GB; the checkpoints are deleted by the session once scored):

```bash
kaggle kernels output <your username>/bda-e6-session -p data/kaggle/out-e6-E6-1-A       # only once status says complete
```

**Then check:** `session_report.json` has no `failed`, `refused`, `stopped` or `deferred` job; `environment.json` says torch `2.11.0+cu130`; copy the run manifests into `experiments/E6/runs/` (username replaced by `KAGGLE_USERNAME`; B0's three from `experiments/M4/runs/` once, as the study's baseline) and run `check_study`; gather the run folders under `data/runs/E6/<arm>/s<seed>`, with B0's three under `data/runs/E6/B0/`. Fill the actual hours in `BUDGET.md` from the quota page.

**B0's curve** is in the pilot's output as `runs/B0/s<seed>/eval_curve/` (no manifest, no weights): copy each `eval_curve` folder into `data/runs/E6/B0/s<seed>/`. Its `eval.json` names the arm, the seed and the sha256 of that run's `model.pt`. B0 is scored once: a re-pushed pilot takes the points an attached output already has.

**The results**, after E6-3 and again after E6-4: `bash experiments/E6/run.sh` (the comparison, the labels, `top5.json`, the words delivered, the curves and the two figures). With a curve point missing it still makes all of them, then lists it and exits non-zero.

**Any re-push of a session** (a job `stopped` or `deferred`, or the session died) **must attach that session's output.** Save it as a private dataset (its own yes, like every dataset) and add it to `dataset_sources`, or attach it in `kernel_sources`, in that session's `kernel-metadata.json`; then push the same folder again. **Without the output the kernel starts from nothing and both runs train again** (about 2.3 h for the pilot's two). With it, a finished run is not run again, one with checkpoints is resumed, and one that has its scores but not its curve points is only scored. A re-run uses hours beyond the estimate: it needs its own yes once the batch's ceiling would be passed.

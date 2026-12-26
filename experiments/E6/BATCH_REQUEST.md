# Batch request: E6 source ablations on Kaggle T4

**E6-0 and E6-1 have run (26 Dec 2026); no later batch has.** After the pilot, a dilution control arm was added (ruling R-M4-18; [frozen.md](frozen.md), amendment of 26 Dec 2026): it needs a new version of the dataset (E6-0b) and runs in E6-2. Each batch below needs the owner's own written yes, with its expected session-hours and its ceiling, and is logged in [../BUDGET.md](../BUDGET.md) before anything is pushed. Cost in money: $0 (Kaggle's free T4 × 2).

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
| E6-0 | upload the private dataset `bda-e6-shards` (563,200,457 bytes `measured`, 624 files: B0's shards and the arms') | – | 0 | 0 | 1 (23–29 Dec) |
| E6-1 pilot | `E6-sangraha-verified`, seeds 1234 and 1235; B0's curve points | 1 | 2.5 | 3.0 | 1 |
| E6-0b | new version of `bda-e6-shards`: the same, plus the control's 12 packs (585,789,291 bytes `measured`, 672 files) | – | 0 | 0 | before E6-2 |
| E6-2 | the control and the other six Indic-web arms × seeds 1234, 1235 | 7 | 15.5 | 21.0 | 2 (30 Dec–5 Jan) |
| E6-3 | the other seven arms × seeds 1234, 1235 | 7 | 16.7 | 21.0 | 3 (6–12 Jan) |
| E6-4 | seed 1236 of the top 5 and of the control | 3 | 7.1 | 9.0 | 3–4 (6–19 Jan) |

E6-2's expected hours are an `estimate` from the pilot: 7 sessions × the 2.22 h `measured` of its one two-run session (which also scored B0's curve points). At the E0 rate above the same 7 sessions are 16.7 h `estimate`. Its ceiling is 7 × 3.0 h (`-t 10800`). E6-3's figure is still the E0-rate one.

No speed-lever batches (the plan's L-1 and L-2): the owner declined the lever.

Sessions (the kernel's `JOBS`; one arm a session, both its seeds side by side):

| Batch | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| E6-1 | sangraha-verified | | | | | | |
| E6-2 | control-fineweb2 | sangraha-synthetic | indiccorp-v2 | madlad-400 | hplt-3 | nemotron-indic-specialized | wikipedia |
| E6-3 | sansad-debates | lok-sabha-qa | supreme-court-judgments | pralekha | pmindia | wikisource-indic | indian-english-slice |
| E6-4 | top 1 and 2 | top 3 and 4 | top 5 and control-fineweb2 | | | | |

If the pool build marks an arm `supply_limited` it has no mix: take it out of `ARMS` in `e6_session.py` before the pin, and re-count its batch.

**Gates.** Each row is approved on its own, after the row above has landed and been read.

- **E6-2 only after E6-0b** (the dataset must hold the control's packs, or the kernel refuses the shard list) and with the pin moved to the commit that holds the control's mix.
- **E6-2 only after the pilot passes:** both runs `done`; `python -m bda.proxy.check_study experiments` passes with the pilot's manifests in `experiments/E6/runs/`; the `e6.sangraha-verified` lane share in `composition.jsonl` is 0.100 ± 0.002 over the run; no arm pack wrapped (`pack_epochs` 0); `analyze --delta` runs end to end.
- **E6-4 only while the budget re-walk still holds cut 4** (`python -m bda.proxy.budget … --used <actual so far>`); if it does not, propose cut 4 instead. The top 5 come from `results/top5.json`; read its `missing_arms` first (built arms that have not run are not ranked).

**The pilot's runs stay comparable (ruling R-M4-19, 27 Dec 2026).** `E6-sangraha-verified`'s seeds 1234 and 1235 read the dataset of E6-0 (137 train shards); a third seed would read E6-0b's (149), and no run is trained again for that. `analyze --pools` and `check_study` (which reads `results/pools.json` itself) hold the seeds of one arm to the sha256 of every pack their mix reads, not of every shard of the dataset, and a pack name with two hashes is refused. `train_shard_set_sha256` stays in every manifest.

## Before E6-2 (the control, added 26 December 2026)

- [x] The control's pool is built (`arm_pools --arm E6-control-fineweb2`, then `--summary`): `arms/E6-control-fineweb2.yaml` and `results/pools.json` are committed; B0's and the 14 arms' entries are unchanged ([NOTES.md](NOTES.md)).
- [x] [frozen.md](frozen.md) is amended.
- [x] The E6-2 dry run below passes.
- [ ] The amendment is posted on issue #7.
- [x] The pin is moved: `e6_session.py` pins `8d67ce17e24f17b2a819d80a6b53c68ead85a387`, the merge of PR #66 (the control arm); the release check passes (`BDA_RELEASE=1`, 27 Dec 2026).
- [ ] E6-0b, with the owner's written yes.

### E6-2 dry run with the control (26 December 2026)

Setup: the driver's dry run of the 14 jobs of `JOBS["E6-2"]`, which reads every shard whole against `results/pools.json`. Data: `data/E6`, 149 train and 18 eval shards; train shard set sha256 `14e4c7186b7c43e75f12498e5ab1e96d07d3f3644ceb15d3c632d6e7ccb7a1b1`, eval `82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95`. Tokenizer: the E4b proxy tokenizer (B0's), sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`. Code: this change's branch, not the pin. Hardware: Apple M6 (the plan assumes 2 T4s). Rate: 12,985 tok/s a GPU. Run from a worktree without `data/`, with absolute paths for `--input`, `--mix-dir`, `--pools` and `--tokenizer`.

**Exit status 0, no `REFUSED` job, no pack wraps** (`bda.proxy.capacity --margin 1.1` on all 15 mixes; the control's fullest pack at 0.909, B0's `finemath` at 0.818 in its mix). 7 sessions, two jobs each, 2.28 h a GPU `estimate`; with 0.1 h setup 2.38 h a session, 16.7 h the batch `estimate`.

| Session | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Arm, seeds 1234 and 1235 | control-fineweb2 | sangraha-synthetic | indiccorp-v2 | madlad-400 | hplt-3 | nemotron-indic-specialized | wikipedia |

## Before E6-1

- [x] The pools are built (`experiments/E6/run_pools.sh`); `arms/*.yaml` and `results/pools.json` are committed. All 14 arms built; none is `supply_limited`.
- [x] The frozen E6 text ([frozen.md](frozen.md): arms, target slices, mix arithmetic, seeds, δ, the rule) is posted on issue #7 (https://github.com/daharalabs/bharat-data-atlas/issues/7#issuecomment-8088723142, 26 Dec 2026).
- [x] The kernel is pinned (below).
- [x] The dry runs below pass; their output is recorded here (26 December 2026).

### The pin

`e6_session.py` pins `COMMIT` to the merge of PR #62 on `main`, which holds the E6 driver, the arm mixes and `results/pools.json`. The kernel refuses to run on the placeholder of 40 zeros. After any later change to the proxy code, a mix or `pools.json`, move the pin to a commit on `main` that holds it. Before every push:

```bash
set -euo pipefail
git switch main && git pull --ff-only
PIN=$(sed -n 's/^COMMIT = "\([0-9a-f]\{40\}\)".*/\1/p' experiments/E6/kaggle/e6_session.py)
git merge-base --is-ancestor "$PIN" origin/main
BDA_RELEASE=1 .venv/bin/pytest -q tests/proxy/test_kaggle.py -k e6_pin
```

The last line fails on each of these:

- the placeholder;
- a pin that is not in the history (or a shallow clone, which does not have the history);
- a pinned commit that lacks the driver's E6 flags, `train.py`'s record of the parent's mix, the arm mixes or `pools.json`;
- proxy code (`src/bda/proxy/{kaggle,train,eval_bpb,mixture,model,muon,shards,capacity,bench}.py`), a mix or `pools.json` changed since the pin;
- an `ARMS` entry of `e6_session.py` with no mix in the pinned tree.

### Dry runs on the Mac (26 December 2026)

Nothing is written by these and nothing uploaded. To repeat them, run with `bash` (the lists must split into words) from the main checkout, which holds `data/`. The run recorded below used the same code from a worktree without `data/`, so it gave the inputs as absolute paths and added `--tokenizer`.

```bash
dry() {
  .venv/bin/python -m bda.proxy.kaggle --dry-run --input data/E6 --mix-dir experiments/E6/arms \
    --tok-s 12985 --max-hours 2.7 --curve-steps 4272,5188 --prune-after-score --jobs "$@"
}
pairs() { for arm in "$@"; do printf 'E6-%s:1234,E6-%s:1235,' "$arm" "$arm"; done | sed 's/,$//'; }
third() { for arm in "$@"; do printf 'E6-%s:1236,' "$arm"; done | sed 's/,$//'; }
A2="control-fineweb2 sangraha-synthetic indiccorp-v2 madlad-400 hplt-3 nemotron-indic-specialized wikipedia"
A3="sansad-debates lok-sabha-qa supreme-court-judgments pralekha pmindia wikisource-indic indian-english-slice"
dry "$(pairs sangraha-verified)" --score-checkpoints data/runs/B0     # E6-1
dry "$(pairs $A2)"                                                    # E6-2
dry "$(pairs $A3)"                                                    # E6-3
dry "$(third <the five of results/top5.json> control-fineweb2)"       # E6-4
```

**Setup of this record.** What: the driver's dry run of every batch, which reads every shard whole against `results/pools.json`. Data: `data/E6` and 18 eval shards, sha256 `82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95`; tokenizer sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`. Hardware: Apple M6 (the plan assumes 2 T4s). Date: 2026-12-26. Hours are `estimate`s at 12,985 tok/s. The E6-1 and E6-3 rows ran before the control was added, on 137 train shards (set sha256 `5904a6dc2632ddf18498c650c18f3c0ce49e6b1fc8a59be9f63ad1467d19c012`) with the pinned commit's code; the E6-2 and E6-4 rows ran with it, on 149 (`14e4c7186b7c43e75f12498e5ab1e96d07d3f3644ceb15d3c632d6e7ccb7a1b1`) with this change's code. No arm of E6-1 or E6-3 reads the 12 new packs.

**Every batch planned with no `REFUSED` job and exit status 0.** The sessions are the kernel's `JOBS`, one for one.

| Batch | Jobs | Sessions | Driver hours a GPU | Session-h (+ 0.1 setup) | Batch session-h |
|---|---|---:|---|---:|---:|
| E6-1 | `E6-sangraha-verified` 1234 and 1235; 3 B0 scoring jobs (seeds 1234, 1235, 1236; 2 points each) | 1 | 2.36 (seed 1234, B0 1234 and 1236) and 2.32 (seed 1235, B0 1235) | 2.46 | 2.5 |
| E6-2 | 14: the control and six arms × 1234, 1235 | 7 | 2.28 and 2.28 | 2.38 | 16.7 |
| E6-3 | 14: seven arms × 1234, 1235 | 7 | 2.28 and 2.28 | 2.38 | 16.7 |
| E6-4 | 6: the top five and the control × 1236 | 3 | 2.28 and 2.28 | 2.38 | 7.1 |

The top five are not known yet, so E6-4 was checked with five stand-ins and the control. The batch table above plans E6-2 at 15.5 h, from the pilot's measured session; 16.7 h is the same seven sessions at the E0 rate.

**Draws against pools** (no pack wraps). A run trains 99,991,552 tokens (6,103 steps), and an arm's lane draws 9,999,155 of them `estimate`. Pool tokens are `measured`; the fill is the expected draw over the pool, for the fullest pack of the arm's lane. Reproduce with `python -m bda.proxy.capacity --mix experiments/E6/arms/<arm>.yaml --pools experiments/E6/results/pools.json --tokens 99991552`.

| Arm (`E6-…`) | Arm packs | Arm pool tokens | Fullest arm pack's fill |
|---|---:|---:|---:|
| control-fineweb2 | 12 | 11,012,566 | 0.909 |
| sangraha-verified | 12 | 11,011,106 | 0.909 |
| sangraha-synthetic | 12 | 11,046,150 | 0.909 |
| indiccorp-v2 | 12 | 10,999,929 | 0.909 |
| madlad-400 | 12 | 11,025,119 | 0.909 |
| hplt-3 | 12 | 11,017,544 | 0.909 |
| nemotron-indic-specialized | 12 | 11,017,687 | 0.909 |
| wikipedia | 12 | 11,014,290 | 0.909 |
| sansad-debates | 2 | 11,014,551 | 0.909 |
| lok-sabha-qa | 1 | 11,001,766 | 0.909 |
| supreme-court-judgments | 1 | 11,000,699 | 0.909 |
| pralekha | 11 | 11,005,716 | 0.909 |
| pmindia | 12 | 11,013,135 | 0.909 |
| wikisource-indic | 9 | 11,162,720 | 0.909 |
| indian-english-slice | 1 | 10,999,521 | 0.909 |

The fullest of B0's packs in any arm's mix is `finemath`, at 0.818. The driver checks wrapping with the nominal 100,000,000 tokens (10,000,000 for the arm lane), and nothing wraps there either.

**E6-0 staging, checked** (the dataset as E6-0 uploaded it, without the control; E6-0b below adds it). The stage command below, written to a temporary folder (then deleted; nothing uploaded):

- 624 files = 4 × 155 shards of `pools.json` (34 of B0's, 121 of the arms') + 4; 563,200,457 bytes `measured`.
- `pools.json` identical to the committed one; `dataset-metadata.json` has `isPrivate: true`, licence `other`.
- `README.md` is titled `bda-e6-shards` and lists all 155 shards with their licences; its CC BY-SA notices name `eval/india_knowledge`, the 12 Wikipedia shards and the 9 Wikisource shards, and its amber notes the 12 HPLT and the 12 Nemotron shards.

## E6-0: the private dataset

```bash
python -m bda.proxy.kaggle --stage-dataset data/kaggle/bda-e6-shards --input data/E6 --mix-dir experiments/E6/arms
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/bda-e6-shards/dataset-metadata.json
kaggle datasets create -p data/kaggle/bda-e6-shards --dir-mode zip                     # AFTER the yes
kaggle datasets files <your username>/bda-e6-shards                                    # expect shards/ unpacked
```

The first command copies locally only. It reads every shard whole, and writes four files a shard of `pools.json` (34 of B0's and the arms') plus `tokenizer.json`, `pools.json`, `README.md` and `dataset-metadata.json`; it raises on any other count. Staged on 26 December 2026: 624 files, 563,200,457 bytes `measured` (above).

- **Privacy: private.** Never pass `-u`/`--public`, and keep `isPrivate` (see [../B0/BATCH_REQUEST.md](../B0/BATCH_REQUEST.md)).
- **Licences**, per shard in the staged `README.md`, with CC BY-SA notices for the Wikipedia and Wikisource shards and amber notes for HPLT and Nemotron. `tokenizer.json` is research use only. The text is in this private dataset only, never in the public repo.

Checklist:

- [ ] The owner's written yes for E6-0; `df -h` shows at least 15 GiB free.
- [ ] The staged `README.md` read once.

## E6-0b: the new version of the dataset (the control's packs)

```bash
python -m bda.proxy.kaggle --stage-dataset data/kaggle/bda-e6-shards-v2 --input data/E6 --mix-dir experiments/E6/arms
sed -i '' 's/KAGGLE_USERNAME/<your username>/' data/kaggle/bda-e6-shards-v2/dataset-metadata.json
kaggle datasets version -p data/kaggle/bda-e6-shards-v2 --dir-mode zip -m "E6 control arm packs"  # AFTER the yes
kaggle datasets files <your username>/bda-e6-shards                                                # expect shards/ unpacked
```

**The packs already uploaded must stay byte-identical in the new version**: E6-1's runs were trained on them, and `analyze` and `check_study` refuse a pack name with two hashes. After staging and before uploading, check the staged `pools.json` against the one E6-1 ran on (the kernel checks each shard against `pools.json`):

```bash
python - <<'PY'
import json, subprocess
old = json.loads(subprocess.check_output(["git", "show", "a19688b88f5f776b6e42118838a43171fee8164c:experiments/E6/results/pools.json"]))
new = json.load(open("data/kaggle/bda-e6-shards-v2/pools.json"))
rows = lambda pools: {(s["split"], s["name"]): s["manifest_sha256"] for s in pools["shards"]}
assert all(rows(new).get(pack) == sha for pack, sha in rows(old).items()), "a pack of E6-0 changed: do not upload"
print(f"{len(rows(old))} packs of E6-0 unchanged, {len(rows(new)) - len(rows(old))} new")
PY
```

It must print `155 packs of E6-0 unchanged, 12 new`.

672 files = 4 × 167 shards of `pools.json` (34 of B0's, 133 of the arms') + 4; 585,789,291 bytes `measured`, staged on 26 December 2026 to a temporary folder, then deleted; nothing was uploaded. The dataset stays private.

Checklist:

- [ ] The owner's written yes for E6-0b; `df -h` shows at least 15 GiB free.
- [ ] The staged `README.md` read once (the 12 `control-fineweb2` shards are FineWeb-2, ODC-By-1.0).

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

**E6-4** also sets the five arms of `results/top5.json`, in its order (the kernel adds the control to session C):

```bash
sed -i '' 's/^BATCH = "E6-1"/BATCH = "E6-4"/; s/^TOP5 = ()/TOP5 = ("E6-<1>", "E6-<2>", "E6-<3>", "E6-<4>", "E6-<5>")/' "$OUT/e6_session.py"
```

**Download each session's output before pushing the next** (a push is a new version of the same kernel), after `df -h` (about 0.5 GB a session `estimate`: two `model.pt` of 0.23 GB; the checkpoints are deleted by the session once scored):

```bash
kaggle kernels output <your username>/bda-e6-session -p data/kaggle/out-e6-E6-1-A       # only once status says complete
```

**Then check:** `session_report.json` has no `failed`, `refused`, `stopped` or `deferred` job; `environment.json` says torch `2.11.0+cu130`; copy the run manifests into `experiments/E6/runs/` (username replaced by `KAGGLE_USERNAME`; B0's three from `experiments/M4/runs/` once, as the study's baseline) and run `check_study`; gather the run folders under `data/runs/E6/<arm>/s<seed>`, with B0's three under `data/runs/E6/B0/`. Fill the actual hours in `BUDGET.md` from the quota page.

### E6-1: run and checked (26 December 2026)

Setup: one session, Tesla T4 × 2, torch 2.11.0+cu130, code `a19688b88f5f776b6e42118838a43171fee8164c` (all `measured`, from the session's output). The quota page was not read.

- [x] `session_report.json`: `ok`; all 5 jobs (2 training runs, B0's 3 scoring jobs) `done`; 2.22 h `elapsed_h` `measured`.
- [x] `environment.json`: torch `2.11.0+cu130`, the image's own (nothing reinstalled).
- [x] Output downloaded; each run's `model.pt` has the sha256 of its manifest, and every curve point (steps 4,272 and 5,188; `E6-sangraha-verified` seeds 1234 and 1235, B0 seeds 1234 to 1236) names its run's model.
- [x] Manifests in `experiments/E6/runs/` (B0's three from `experiments/M4/runs/`); `check_study experiments`: 0 errors.
- [x] Run folders gathered under `data/runs/E6/`.

The other gates for E6-2: the `e6.sangraha-verified` lane share over the run is 0.10000 (seed 1234) and 0.10000 (seed 1235) `measured`; `pack_epochs` is 0 for every pack; `experiments/E6/run.sh` (with `analyze --delta`) runs end to end on these runs. Its tables are not committed: the results come after E6-3.

**B0's curve** is in the pilot's output as `runs/B0/s<seed>/eval_curve/` (no manifest, no weights): copy each `eval_curve` folder into `data/runs/E6/B0/s<seed>/`. Its `eval.json` names the arm, the seed and the sha256 of that run's `model.pt`. B0 is scored once: a re-pushed pilot takes the points an attached output already has.

**The results**, after E6-3 and again after E6-4: `bash experiments/E6/run.sh` (the comparisons with B0 and with the control, the labels against the control, `top5.json`, the words delivered, the curves and the two figures). With a curve point missing it still makes all of them, then lists it and exits non-zero.

**Any re-push of a session** (a job `stopped` or `deferred`, or the session died) **must attach that session's output.** Save it as a private dataset (its own yes, like every dataset) and add it to `dataset_sources`, or attach it in `kernel_sources`, in that session's `kernel-metadata.json`; then push the same folder again. **Without the output the kernel starts from nothing and both runs train again** (about 2.3 h for the pilot's two). With it, a finished run is not run again, one with checkpoints is resumed, and one that has its scores but not its curve points is only scored. A re-run uses hours beyond the estimate: it needs its own yes once the batch's ceiling would be passed.

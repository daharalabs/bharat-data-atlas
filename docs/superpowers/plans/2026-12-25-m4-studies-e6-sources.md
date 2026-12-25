# M4 studies, part 1: the T4 cut decision, the deferred proxy fixes, and E6 source ablations — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Apply the spec's cut order to the measured T4 speed and record the decision, fix the eight items the last phase's final review deferred, and prepare, run (batch by batch, each only after the owner's written yes) and analyse E6: B0 against B0 with 10% of its tokens swapped to one source.

**Architecture:**
- **Budget** (`bda.proxy.budget`): one function prices every remaining study at the measured 12,985 tok/s; a second walks the spec's cut order until the program fits a stated weekly budget. The decision doc, BUDGET.md and the issue comments quote its output, so every hour figure is reproducible.
- **Deferred fixes**: branch provenance and a same-schedule check (`train`, `check_study`); per-arm setup lines, the torch set, a baseline-versus-`delta.json` check and the Kaggle `docs.csv` quirk (`analyze`); a pool-capacity check that catches wrapping (`capacity`, which also sizes E18's math pool); the ZWJ edge case of E5's stop-word tokens (`filters.heuristics`).
- **E6**: each arm is B0's mix with all four lanes scaled by 0.9 and a new lane `e6.<source>` at 0.10. Arm pools are new samples screened against the 18 frozen eval slices, written as `bda-shard-v1` shards beside B0's, staged as one private Kaggle dataset, trained two runs per session, scored on the 18 slices (plus a 100-documents-per-slice curve at steps 4,272 and 5,188), compared with B0's δ-fixed runs by `analyze`, and judged by the frozen E6 rule.

**Tech Stack:** Python 3.12 (uv venv), PyTorch 2.16 on the Mac / 2.11.0+cu130 on Kaggle (B0's), HF `datasets`/`huggingface_hub` streaming, `pyarrow`, `numpy`, `pandas`, `zstandard` (HPLT shards), `matplotlib`, `pytest`, `ruff`; `gh`; the Kaggle CLI, used only by the owner-approved batch commands.

**Spec:** `docs/specs/2026-12-22-bharat-data-atlas-design.md` (v2): E0 rule (line 134), E6 card (170–174), Proxy design (273–286), Run budget and cut order (357–422), Licence rules (482–488). Format and constraints follow `docs/superpowers/plans/2026-12-23-m3-m4setup-filters-vocab-proxy.md`. Measured inputs: `experiments/E0/calibration.json` (`kaggle_t4`), `experiments/B0/NOTES.md` ("B0 on Kaggle T4"), `experiments/B0/results/delta.json`, `experiments/BUDGET.md`.

## Owner decisions (25 Dec 2026)

- **Budget:** about 30 free Kaggle GPU-hours a week `estimate`, with Kaggle work running to about 9 Feb 2027 (6 weeks, 162 usable session-hours at a 0.9 factor).
- **Cuts:** approved: (1) all of Tier 3; (2) A5's 31B leg. Cuts (3)–(5) are held and re-checked after every batch.
- **Speed lever:** declined. **Task 6 is not executed**; T4 runs keep fp32 Newton–Schulz, as B0 did.
- **E6 arm set:** as planned. Project Madurai and NPTEL are dropped unless cleared. HPLT, Nemotron, Wikipedia and Wikisource text goes only into private Kaggle datasets. Supreme Court text comes from the CC-BY-4.0 mirror.
- **Every Kaggle batch** still needs its own written yes.

**Correction, 25 Dec 2026:** figures recomputed with 14 E6 arms and unrounded sums — Tier 1 124.33, Tier 2 27.67–39.67, Tier 3 9.60–10.60, all 161.60–174.60, after cuts 1+2 147.16–154.16 against 162.0 (session-hours, `estimate`; `python -m bda.proxy.budget`); no speed-lever batches; post the Task 1 PR's issue texts, not the text in Task 1, Step 7. Task 11's re-walk follows the decision doc's re-walk rule (`--used` counts session-hours from 30 Dec only, plus `--done` for runs finished whenever they ran and `--generated` for pools already built).

## Global Constraints

- **$0 real money.** **No Kaggle or Modal job without the owner's explicit written approval of that batch**, given with its estimated session-hours and a ceiling. Each batch is logged in `experiments/BUDGET.md` (week, batch, expected and ceiling session-hours, owner's yes) **before** its kernel is pushed, and its actual hours (Kaggle quota page) after. Read the weekly quota on kaggle.com before each push. No dataset is created or versioned without its own yes. This plan prepares every batch and runs none of them without that yes.
- **Kaggle limits.** A session is killed at 12 h. Pair sessions run with `MAX_HOURS = 2.5` and `-t 10800`. A session that dies is resumed per `experiments/B0/BATCH_REQUEST.md` ("If a session dies"); a re-run past the approved ceiling needs a new yes.
- **Pinned kernels.** Every kernel installs `github.com/daharalabs/bharat-data-atlas` at a 40-hex commit that is on `origin/main` (`git merge-base --is-ancestor <pin> origin/main` passes before the push). A PR that carries a pinned commit merges with a **merge commit**, never squash or rebase, so the pin stays on `main`.
- **One platform per study.** Every E6 run and its baseline: Tesla T4, fp16, torch 2.11.0+cu130 (B0's), `ns_dtype` fp32, tokenizer sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`, eval shard set sha256 `82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95`. The only exception is the optional speed lever (Task 6): if the owner adopts it, B0 is re-run with fp16 Newton–Schulz before any E6 run and every E6 run uses it too.
- **Public repo** `github.com/daharalabs/bharat-data-atlas`. Commits use `Sourav Dhar <77230460+sourav-dhar@users.noreply.github.com>`. **No AI attribution** in commits, PRs or issues. Never commit lab data, tokens, keys, Kaggle usernames or private paths (`/Users/...`, `.local`); the username goes only into copies under `data/`.
- **Numbers.** Every number in a committed table, issue or PR is tagged `measured`, `published` (with link) or `estimate`, under a setup line (what, data, tokenizer sha256, hardware, precision, torch, seeds, date), and is reproducible from a committed script (`run.sh`, `run_pools.sh`, `python -m bda.proxy.budget`). A wrong published number is fixed in a follow-up PR that says so, never silently edited.
- **Course** cited (T#/L#/W#), never copied; short quotes with credit only. **Classmates' code** is re-implemented and cited, never pasted. **Only the owner's own lab code** may be vendored, with the existing credit header.
- **Licences** (spec "Licence rules"). Code Apache-2.0. Commit a data sample only if CC0/CC-BY/ODC-By and under 1 MB; otherwise manifests only. Never commit FLORES or benchmark text, PII strings, or any training text of a share-alike or amber source (Wikipedia, Wikisource, Nemotron-Indic-Specialized, HPLT): that text goes only into the private Kaggle dataset with its licence notice. Never train on `red` or `hold` sources. **Never download IndicSafe.** No Kokborok data. The proxy tokenizer and `agentic_json` are research use only.
- **Mac.** Long jobs run under `caffeinate -ims`. One heavy job at a time. Disk: the brief records about 24 GiB free (`df -h` read 54 GiB on 24 Dec); plan to the lower figure. This plan's new data stays under `data/E6` and `data/runs/E6`, at most 8 GB of samples and shards plus about 0.25 GB of `model.pt` per finished run; run `df -h /System/Volumes/Data` before each fetch, build and download, and stop below 15 GiB free.
- **One branch and one PR per task**, "Refs #7" (E6) or the task's own issue, the results tables in the PR, the review subagent's findings as PR review comments. The owner merges.

## Review Focus

1. **Kaggle's image changes torch between B0 (2.11.0+cu130) and an E6 session.** Expected: the kernel installs `torch==2.11.0` from the cu130 wheel index, or stops before training with a message naming both versions; a run with another torch minor never enters the study. Tests: `test_e6_kernel_pins_b0_torch` (Task 9), `test_check_study_flags_torch_minor_mix` (Task 2).
2. **An arm pool is smaller than what one run draws from it, so the sampler silently starts a second epoch** (PMIndia, Wikisource and single-language packs are the likely ones; E18's math pack certainly). Expected: the dry run and the driver refuse the job, naming the pack, its pool tokens and the draw. Tests: `test_capacity_flags_wrapping_arm_pack` and `test_capacity_sizes_e18_math` (Task 4), `test_driver_refuses_wrapping_job` (Task 9).
3. **An arm pool holds eval-slice text** (Sangraha and IndicCorp crawl the same pages as FineWeb-2's test split; the Indian-English pool comes from the same FineWeb `.in` hosts as `en_indian`). Expected: such train documents are dropped at build time and the built shards are re-decoded and checked disjoint; the eval slices never change. Test: `test_arm_pool_disjoint_from_eval` (Task 8).
4. **The comparison pairs an arm with B0 runs that are not the runs δ was fixed on** (a replica, a re-scored run, B0′ after the speed lever, a B0 trained on other shards). Expected: `analyze --delta` refuses, naming the run and the setting that differs. Test: `test_compare_refuses_baseline_not_delta_runs` (Task 3).
5. **The E6 dataset is rebuilt between batches** (an arm pool fixed after the pilot), so seeds of one arm, or an arm and B0, read different shard sets under one name. Expected: `check_study` fails on the shard hash, and the driver refuses a dataset whose `pools.json` is not the committed one. Tests: `test_check_study_flags_rebuilt_arm_pool` (Task 2), existing `verify_inputs` tests (unchanged).

---

### Task 1: The cut decision: a budget calculator, the decision doc, BUDGET.md and the issue texts

**Files:**
- Create: `src/bda/proxy/budget.py`, `experiments/budget_plan.yaml`, `docs/decisions/2026-12-25-kaggle-cut-order.md`
- Modify: `experiments/BUDGET.md` (a "Plan to 9 Feb" section under the weekly table)
- Test: `tests/proxy/test_budget.py`

**Interfaces:**
- Consumes: `kaggle.estimate_hours(tokens, tok_s)` (= `tokens / tok_s / 3600 + 0.1`), `experiments/E0/calibration.json["kaggle_t4"]["tok_s_for_batch_2"]`.
- Produces:
  - `SESSION_SETUP_H = 0.1` (clone, install, preflight; B0's two sessions took 2.36 and 2.24 h for runs estimated at 2.24 h).
  - `SHORT_RUN_GPU_CAP_H = 6.0`.
  - `@dataclass(frozen=True) class Study: name: str; tier: int; runs: tuple[int, ...]; per_run_extra_h: float = 0.0; generation_h: tuple[float, float] = (0.0, 0.0); cut: int | None = None` (`cut` is the cut-order step that removes it, 1–5).
  - `study_hours(study: Study, tok_s: float) -> tuple[float, float]`: runs of ≥ 100M tokens one per GPU, two per session (each session = the longer run's estimate + extra + setup); shorter runs packed greedily (largest first) on two GPUs up to `SHORT_RUN_GPU_CAP_H` per GPU per session; plus `generation_h` (low, high).
  - `load_plan(path: Path) -> list[Study]`; `program_hours(studies, tok_s) -> dict` (by tier, low/high, and total).
  - `walk_cut_order(studies, tok_s, *, usable_h: float, done: tuple[str, ...] = ()) -> dict` (studies named in `done` are left out): applies cuts 1, 2, … in order, stopping at the first step whose **high** total ≤ `usable_h`; returns `applied`, `held` (with each held cut's saving), totals before and after, slack.
  - CLI: `python -m bda.proxy.budget --plan experiments/budget_plan.yaml --tok-s 12985 --weekly 30 --weeks 6 --reserve 0.10 [--used <session-h> --done <study>,...]` prints the table and the walk; `--used` subtracts hours already spent from the usable budget and `--done` drops finished studies, for the re-walk after each batch.

**`budget_plan.yaml`** (spec "Run budget" rows, B0 done; tokens per run; E6 carries 0.04 h a run for its two 100-document curve scorings):

| Study | Tier | Runs × tokens | Extra | Generation h | Cut |
|---|---|---|---|---|---|
| E6 sources | 1 | 32 × 100M (16 arms × 2) | 0.04 | – | – |
| E6 third seeds | 1 | 5 × 100M | 0.04 | – | 4 |
| E7 | 1 | 12 × 100M | | | |
| E13 | 1 | 10 × 100M | | | |
| E14 | 1 | 8 × 100M | | | |
| E16 | 1 | 4 × 100M | | | |
| E17 | 1 | 8 × 100M | | | |
| E18 | 1 | 12 × 15M | | | |
| E21 25M | 1 | 12 × 25M | | | |
| E21 300M | 1 | 6 × 300M (cut 3: 6 × 200M) | | | 3 |
| E11 core | 1 | 16 × 30M | | | |
| E11 anneal-vs-full | 1 | 2 × 100M | | | |
| E10 a, b | 2 | 4 × 100M | | | 5 |
| E17b | 2 | 4 × 100M | | | 5 |
| E22 | 2 | 2 × 100M | | | |
| E11 A4, A5-12B, A6, A8 | 2 | 8 × 30M | | 5–12 | |
| E11 A5-31B | 2 | 2 × 30M | | 4–9 | 2 |
| E11-D | 2 | 8 × 30M | | | |
| E10c/d, E23, E11 A9 | 3 | 4, 2 × 100M; 4 × 30M | | 1–2 (A9) | 1 |

The generation hours are the spec's 10–23 h for A5, A8 and A9 [estimate], split here by generator size because no T4 vLLM probe has run; E0's vLLM probe replaces them.

**Expected output at 12,985 tok/s** (all `estimate`, built on the `measured` rate):
- One 100M run 2.239 h; a pair session 2.339 h (E6: 2.379).
- Totals: Tier 1 **129.11**; Tier 2 **27.68–39.68**; Tier 3 **9.60–10.60**; all **166.39–179.39** session-h.
- Budget: 30 h/week quota `estimate` × 6 Kaggle weeks (30 Dec–9 Feb) × 0.9 (10% rerun reserve, the spec's "+10% reruns") = **162.0** usable. Week 1's remaining 25.1 h (30 − 4.89 used) is not counted: it is buffer.
- Walk: after cut 1 (all Tier 3, −9.60 to −10.60): 156.79–168.79, still over at the high end; after cut 2 (A5's 31B leg, −4.84 to −9.84): **151.95–158.95 ≤ 162.0**, slack 3.05–10.05. **Applied: 1 and 2. Held:** 3 (E21 300M → 200M, saves 6.41), 4 (E6 third seeds, 7.14), 5 (E10 a/b and E17b, 9.36).

- [ ] **Step 1: Write the failing tests** in `tests/proxy/test_budget.py`:
  - `test_run_hours_at_measured_rate`: `estimate_hours(100_000_000, 12_985) == pytest.approx(2.2392, abs=1e-4)`.
  - `test_pair_sessions_for_long_runs`: E6 sources → `(38.07, 38.07)` within 0.01; E6 third seeds (5 runs) → 3 sessions, 7.14.
  - `test_short_runs_packed`: E18 → 2.63; E11 core → 6.03; E21 300M → 19.85; at 200M → 13.44.
  - `test_program_totals`: the plan file gives 129.11 / (27.68, 39.68) / (9.60, 10.60), within 0.01.
  - `test_walk_stops_at_first_fit`: `walk_cut_order(..., usable_h=162.0)` applies `[1, 2]`, ends at (151.95, 158.95) and holds `{3: 6.41, 4: 7.14, 5: 9.36}`; with `usable_h=153.0` it applies `[1, 2, 3]` (high 152.54).
  - `test_walk_with_used_hours`: `walk_cut_order(..., usable_h=162.0 - 40.0, done=("E6 sources",))` prices only the studies not in `done` against 122 usable.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/proxy/test_budget.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `budget.py`** with the signatures above and the plan file.
- [ ] **Step 4: Run.** Expected: PASS. Then `.venv/bin/pytest -q -m "not net and not slow" && .venv/bin/ruff check .`: all pass.
- [ ] **Step 5: Write the decision doc** `docs/decisions/2026-12-25-kaggle-cut-order.md` (≤ 1 page): the trigger (E0 rule, spec line 134: T4 < 15k tok/s; measured 12,985 on the slower GPU, 13,883 on the other; line 406's own trigger, < 20k, is also met), the weekly-budget assumption and its tag, the CLI's table pasted with its setup line, the walk, what is cut and what is held, and the re-walk rule: **after every batch, `--used` with the actual hours; if the high total exceeds what is left, the next held cut is proposed to the owner before the next batch.** State the alternative the owner may choose instead: if Kaggle work must end by 19 Jan, the spec's own fallback (line 422) applies — Tier 1 only, E21 at 25M/100M — and E6 third seeds go too.
- [ ] **Step 6: Update `BUDGET.md`** with a "Plan to 9 Feb" section: the five E6 batches and the two optional lever batches of Task 9's request (names, expected and ceiling hours, week), all `estimate`, and the line "logged as a batch only after the owner's yes".
- [ ] **Step 7: Write the issue texts** into the PR description (posted in Task 12): for #1 (E0), "T4 measured 12,985 tok/s (slower GPU) `measured`: under the 15k rule, so the cut order is applied: (1) all Tier 3 and (2) A5's 31B leg are cut; (3)–(5) are held and re-checked after every batch. Budget 30 h/week `estimate`, 162 usable session-h to 9 Feb; need 151.95–158.95 after the cuts `estimate`. Decision: docs/decisions/2026-12-25-kaggle-cut-order.md"; for #7 (E6), the same two lines plus "E6 keeps its third seeds for now (cut 4 is held)".
  - Superseded figures: see "Correction, 25 Dec 2026" after the Owner decisions, and post the Task 1 PR's issue texts instead.
- [ ] **Step 8: Commit and open a PR** "Budget: the T4 cut decision". `git commit -m "feat(proxy): budget calculator and the T4 cut decision"`

### Task 2: Branch provenance, a same-schedule check for branched studies, and `ns_dtype` as a study key

**Files:**
- Modify: `src/bda/proxy/train.py`, `src/bda/proxy/check_study.py`
- Test: `tests/proxy/test_train.py`, `tests/proxy/test_check_study.py`

**Interfaces:**
- Consumes: `train._resume_mismatches(checkpoint, code) -> list[dict]`, `train.git_info() -> {"commit", "dirty"}`.
- Produces:
  - Checkpoints gain `"git": git_info()` (older checkpoints have none; read with `.get`).
  - A **new branch** starts with `mismatches = ckpt["resume_mismatches"] + _resume_mismatches(ckpt, code)` (today it starts empty), warns once per entry (`RuntimeWarning`, "branched from a parent trained with another <key>: <parent> → <now>"), and records `branch["parent_git"] = ckpt.get("git")` and `branch["parent_torch"] = ckpt["torch"]`. The manifest gains `branch_parent_git`. If `ckpt.get("git")` is None, the warning says "the parent's git state was not recorded" (B0's checkpoints).
  - `check_study.STUDY_KEYS` gains `"ns_dtype"` (every committed manifest has it).
  - `check_study.branch_schedule_errors(manifests: list[dict]) -> list[str]`: among non-replica runs with a non-null `branch`, every run must share `branch_parent_step`, `schedule["total_steps"]` and `schedule["decay_start"]`; an error names each arm whose value differs from the most common one (the wrong `--decay-start` control of a branched study). `check_study` appends it.

- [ ] **Step 1: Write the failing tests.**
  - `test_branch_inherits_parent_mismatches_and_warns` (CPU, tiny model as in the existing branch tests): parent trained, its checkpoint's `resume_mismatches` set to one entry and its `torch` to `"0.0.0"`; the branch warns, and its manifest's `resume_mismatches` holds the parent's entry plus a `torch` entry, and `branch_parent_git` is the parent's `git`.
  - `test_branch_from_old_checkpoint_without_git_warns`: a checkpoint with `git` deleted gives the "not recorded" warning and `branch_parent_git is None`.
  - `test_check_study_flags_torch_minor_mix` (Review Focus 1): two manifests `2.11.0+cu130` and `2.12.1` → one error naming "torch minor version".
  - `test_check_study_flags_ns_dtype_mix`: fp32 and fp16 in one study → an error naming `ns_dtype`.
  - `test_branch_schedule_errors_names_wrong_control`: three branched arms with `decay_start` 5188 and one with 4272 → one error naming that arm; all equal → `[]`; plain (unbranched) runs are ignored.
  - `test_check_study_flags_rebuilt_arm_pool` (Review Focus 5): two arm runs whose `train_shard_manifests_sha256["e6.x.hi"]` differ → the existing shard error.
  - `test_committed_studies_pass`: `check_study.main(["experiments"]) == 0` on the repo as committed (M4 runs).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/proxy/test_train.py tests/proxy/test_check_study.py -q`. Expected: FAIL on the new tests.
- [ ] **Step 3: Implement** the changes above. `_code_notes` in `analyze` is untouched here (Task 3 words the setup line).
- [ ] **Step 4: Run** the two files, then the whole suite and ruff. Expected: PASS.
- [ ] **Step 5: Commit and open a PR** "proxy: branch provenance and the branched-study schedule check". `git commit -m "fix(proxy): branches inherit parent provenance; check_study checks branch schedules and ns_dtype"`

### Task 3: `analyze`: per-arm setup line, the torch set, the baseline against `delta.json`, the Kaggle `docs.csv` quirk

**Files:**
- Modify: `src/bda/proxy/analyze.py`
- Test: `tests/proxy/test_analyze.py`

**Interfaces:**
- Consumes: Task 2's manifest fields (`branch`, `branch_parent_step`, `branch_parent_git`, `ns_dtype`); `delta.json` keys `seeds`, `bpb_by_seed`, `comparable`, `baseline_settings`.
- Produces:
  - `SAME_TRAINING` gains `"ns_dtype"`. `_write_comparison` checks a run against `fixed["comparable"]` **only on the keys that file has** (B0's `delta.json` predates `ns_dtype`); `_check_runs` still checks every run against the first.
  - `find_docs(eval_dir: Path) -> Path`: `eval/docs.csv.gz` if it is a file; else, if `eval/docs.csv` is a **folder** holding exactly one file (Kaggle unpacked the upload into `eval/docs.csv/docs.csv.gz.tmp` in the runs dataset), that file; else `ValueError` naming both paths. `read_docs(path: Path, record: dict) -> pd.DataFrame` picks gzip by the magic bytes `1f 8b` (plain CSV otherwise) and raises unless `len(docs) == record["docs"]` and `docs["tokens"].sum() == record["tokens"]`. `load_runs` uses both.
  - `setup_line(runs, bootstrap=None) -> str`: the shared clause as today, then **one schedule clause per arm**: `"<arm> seeds 1234, 1235: <total_steps> steps, WSD warmup <w>, decay from step <d>"`; for a branched arm `"<arm> seeds …: branched at step <parent_step> from a <parent mix name> checkpoint (parent sha256 <first 10>), <new steps> new steps to step <total>, no warmup, decay from step <d>"`. **torch**: `"torch 2.11.0+cu130"` when all runs agree, else `"torch 2.11.0+cu130 (B0/1234, …), 2.12.1 (…)"`, and the same for `ns_dtype`.
  - `check_baseline(runs: list[Run], fixed: dict, baseline: str) -> None`. For `baseline == fixed["baseline"]`: every baseline run's seed is in `fixed["seeds"]`, `{k: manifest[k] for k in SAME_IN_ARM} == fixed["baseline_settings"]`, and its bpb per slice and group equals `fixed["bpb_by_seed"][name][str(seed)]` within 1e-9 (so these are the very runs δ came from). For a branch baseline `f"{fixed['baseline']}@<step>"`: the same minus `schedule`, plus `branch_parent_step == <step>`. Anything else raises `ValueError` naming the run and the key. `_write_comparison` calls it before `compare`.
  - `_code_notes` adds `"branched from a parent with another <key>: <names>"` from Task 2's inherited entries.

- [ ] **Step 1: Write the failing tests** (fixtures from the existing `test_analyze.py` run builders):
  - `test_find_docs_accepts_kaggle_folder_quirk`: `eval/docs.csv/docs.csv.gz.tmp` holding gzip bytes, and once holding plain CSV, both load and match the record; a folder with two files raises.
  - `test_read_docs_refuses_short_file`: a record saying 9,000 docs and a file of 8,999 raises.
  - `test_setup_line_names_each_arms_schedule`: arms with decay 5188 and a branched arm with decay 5600 both appear with their own numbers; the branched one says "branched at step".
  - `test_setup_line_lists_torch_set`: two torch versions are both named with their runs.
  - `test_compare_refuses_baseline_not_delta_runs` (Review Focus 4): a B0 run whose bpb differs from `bpb_by_seed` by 1e-4 → `ValueError` naming the run; a B0 run with another `train_shard_set_sha256` → names that key; a seed not in `fixed["seeds"]` → names the seed.
  - `test_branch_baseline_checked_without_schedule`: `B0@5188` with B0's mix and shards passes; with `branch_parent_step` 4272 it raises.
  - `test_old_delta_without_ns_dtype_still_compares`: a `fixed["comparable"]` without `training ns_dtype` passes when every run says fp32.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/proxy/test_analyze.py -q`. Expected: FAIL on the new tests.
- [ ] **Step 3: Implement** with the signatures above.
- [ ] **Step 4: Run**, then the suite and ruff. Expected: PASS. Then re-run B0's committed numbers as a guard: `python -m bda.proxy.analyze --repeat-diff --runs-dir data/kaggle/out-b0-B/runs --arm B0 --seed 1236` gives the committed `repeat_diff.json` values (setup line wording aside).
- [ ] **Step 5: Commit and open a PR** "analyze: per-arm setup lines, baseline check, docs.csv quirk". `git commit -m "fix(analyze): per-arm schedules and torch set in the setup line; baseline must be delta's runs; tolerate Kaggle's unpacked docs.csv"`

### Task 4: Pool capacity: refuse a run that would wrap a pack, and size E18's math pool

**Files:**
- Create: `src/bda/proxy/capacity.py`, `experiments/M4/capacity_e18.json`
- Test: `tests/proxy/test_capacity.py`

**Interfaces:**
- Consumes: `load_mix(path) -> MixWeights` (lanes, `packs` weights; a lane without pack weights goes by pool token counts, as `MixtureSampler` does); a `pools.json` (`shards[]` with `name`, `lane`, `split`, `token_count`).
- Produces:
  - `pack_draws(mix: MixWeights, pool_tokens: dict[str, int], lane_of: dict[str, str], tokens: int) -> dict[str, float]`: expected tokens each pack serves in a run of `tokens`: lane share × tokens × the pack's share in its lane.
  - `capacity_report(mix_path: Path, pools_path: Path, *, tokens: int, parent: tuple[Path, int] | None = None, margin: float = 1.0) -> list[dict]`. With `parent = (parent_mix, parent_steps)`, each pack's `drawn_before` = `pack_draws(parent_mix, …, parent_steps × STEP_TOKENS)`. Rows: `pack`, `pool_tokens`, `drawn_before`, `draw`, `fill = (drawn_before + draw) / pool_tokens`, `wraps = fill > 1 / margin`. Sorted by `fill`, largest first.
  - `refuse_wrapping(report: list[dict]) -> None`: `ValueError` listing every wrapping pack as `"<pack>: pool <n>, needs <drawn_before + draw>"`.
  - Pool-building rule for new arms (Task 8): `margin = 1.1`.

**E18's numbers** (the deferred "E18 math pool will wrap", frozen in the test): B0 to step 5,188 draws math_stem 5,188 × 16,384 × 0.15 = 12,750,029 tokens; anneal (b) math/code/web 45/20/35 for the 915 steps to 6,103 draws 0.45 × 14,991,360 = 6,746,112 more; 19,496,141 > the 16,516,265 of `finemath` + `pes2o` → wraps. Required at margin 1.1: ≥ 21,445,755 tokens, i.e. each of the two packs ≥ 10,722,878 (from 8.25M). `capacity_e18.json` records this with tag `estimate` (expected draws, not a run) and the command that wrote it; E18's own plan builds the larger pool.

- [ ] **Step 1: Write the failing tests.**
  - `test_pack_draws_b0`: B0's mix and committed `pools.json`, 99,991,552 tokens → `fineweb-edu` ≈ 54.995M, `finemath` ≈ `pes2o` ≈ 7.499M, each `fineweb-2.<lang>` = 0.15 × tokens × its share; sum = tokens within 1.
  - `test_b0_does_not_wrap`: every B0 pack `fill < 1/1.1 + 1e-6` (the 1.1 rule held).
  - `test_capacity_flags_wrapping_arm_pack` (Review Focus 2): an arm mix whose `e6.x` lane is 0.10 over a fixture pool of 8,000,000 tokens → `wraps` for that pack and `refuse_wrapping` names it.
  - `test_capacity_sizes_e18_math`: the E18 (b) mix written as a fixture with `parent=(B0 mix, 5188)` gives math `drawn_before + draw` = 19,496,141 ± 2 and wraps; the required size at margin 1.1 is 21,445,755 ± 2.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/proxy/test_capacity.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, plus a CLI `python -m bda.proxy.capacity --mix <yaml> --pools <json> --tokens <n> [--parent-mix <yaml> --parent-steps <n>] [--margin 1.1] [--out <json>]` that exits 1 on a wrap.
- [ ] **Step 4: Run**, then write `experiments/M4/capacity_e18.json` with the CLI (`--mix tests/proxy/fixtures/e18_b.yaml --pools experiments/B0/results/pools.json --tokens 14991360 --parent-mix experiments/B0/mix.yaml --parent-steps 5188 --margin 1.1 --out experiments/M4/capacity_e18.json`; expected exit 1 and the numbers above).
- [ ] **Step 5: Commit and open a PR** "proxy: pool capacity check; E18 math sizing". `git commit -m "feat(proxy): refuse runs that would wrap a pack; size E18's math pool"`

### Task 5: E5 filters: a joiner left at a stop-word token's edge after punctuation is stripped

**Files:**
- Modify: `src/bda/filters/heuristics.py` (`_EDGE_PUNCTUATION`, `_stop_token`), `experiments/E5/NOTES.md` (a dated correction line if any committed number changes)
- Test: `tests/filters/test_heuristics.py`

**Interfaces:**
- Consumes: `bda.filters.zw.ZWSP, ZWNJ, ZWJ`.
- Produces: `_stop_token(word: str) -> str` strips, at each end, a run of punctuation/symbols (`\p{P}\p{S}`) **together with zero-width characters (U+200B–U+200D) adjacent to that run**, except a ZWJ or ZWNJ that directly follows a virama (`\p{Mn}` with canonical combining class 9), which belongs to the letter (Malayalam old-style chillu, half forms) and is kept. A zero-width character at an end with no punctuation stripped on that side is left alone. Joiners inside a word are never touched.

The deferred note says only "ZWJ before stripped punctuation". This task reads it as: "है\u200d।" became "है\u200d" after stripping "।", so it never matched the stop word "है". **Before implementing, the implementer checks this reading against the final review's note (ask the coordinator); if the note describes another defect, fix that one with the same test style.**

- [ ] **Step 1: Write the failing test** `test_stop_token_edge_joiners`:
  - `_stop_token("है\u200d।") == "है"`; `_stop_token("है।\u200d") == "है"`; `_stop_token("\u200c\"शब्द") == "शब्द"`;
  - `_stop_token("അവന്\u200d,") == unicodedata.normalize("NFC", "അവന്\u200d")` (joiner after virama kept);
  - `_stop_token("ক্\u200dষ") == unicodedata.normalize("NFC", "ক্\u200dষ")` (inner joiner untouched);
  - `_stop_token("है\u200d") == "है\u200d"` (no punctuation stripped, nothing removed); `_stop_token("\u200d।") == ""`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/filters/test_heuristics.py -q`. Expected: FAIL on the new test.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the file and the suite. Expected: PASS.
- [ ] **Step 5: Re-measure E5.** `caffeinate -ims bash experiments/E5/run.sh` (it reuses its slices). Diff the regenerated results against the committed ones. If no committed number changes, say so in the PR. If any does, commit the new results and add to `experiments/E5/NOTES.md` one line per changed table: "Corrected 2026-12-2x: stop-word tokens now drop a joiner left by stripped punctuation (PR #n); <cells> changed, largest change <x> points `measured`." README figures that quote E5 are fixed in Task 12.
- [ ] **Step 6: Commit and open a PR** (Refs #6). `git commit -m "fix(filters): stop-word tokens drop zero-width characters left by stripped punctuation"`

### Task 6: Optional speed lever: fp16 Newton–Schulz on T4, with its own probe (prepared, not run)

**Why fp16 and not bf16:** E0's probe measured bf16 Newton–Schulz **slower** than fp32 on a T4 (0.32 s against 0.20 s for one pass over all 33 matrices `measured`), because a T4 has no bf16 of its own. fp16 runs on the T4's tensor cores, has more mantissa bits than bf16, and the iteration's input is normalised to Frobenius norm ≤ 1, so overflow is not expected. The optimizer is 19.6% of a step `measured` and Newton–Schulz most of it; if fp16 cuts its time 3×, a step is about 11% shorter, ≈ 14.7k tok/s `estimate` — still under 15k, so the cut decision stands either way.

**Price** (`estimate`): probe ≤ 0.5 session-h (ceiling 1.0). Adoption means re-running B0 × 3 with fp16 NS (2 sessions, ≈ 4.7 h, ceiling 6.0) and re-fixing δ into `experiments/B0p/results/delta.json`, **before any E6 run**; saving ≈ 11% of the ≈ 125 h of training left after the cuts ≈ 14 h; net ≈ +9 h of slack. The owner approves the probe and the adoption separately; without a yes, nothing here changes any run (the default stays fp32).

**Files:**
- Modify: `src/bda/proxy/train.py` (`--ns-dtype {auto,fp32,fp16}`, default `auto` = today's `ns_dtype_for(device)`), `src/bda/proxy/muon.py` (fp16 in `_orthogonalize`), `src/bda/proxy/kaggle.py` (`newton_schulz_compare(..., dtype=torch.bfloat16)` parameter; `ns_probe(...)`, `--ns-probe`)
- Create: `experiments/E0/kaggle/ns_probe.py`, `experiments/E0/kaggle/ns-probe-kernel-metadata.json`
- Test: `tests/proxy/test_muon.py`, `tests/proxy/test_train.py`, `tests/proxy/test_kaggle.py`

**Interfaces:**
- Produces:
  - `train.ns_dtype_for(device: str, requested: str = "auto") -> torch.dtype`; the manifest's `ns_dtype` is `"fp16"`, `"bf16"` or `"fp32"`.
  - `kaggle.ns_probe(*, input_root, mix, work, max_hours, device="cuda") -> dict`: per GPU, 300 real B0 steps with `--ns-dtype fp32` then 300 with `fp16` on GPU 0, the reverse order on GPU 1 (the two T4s differ by 7% `measured`, so each config runs on both); `newton_schulz_compare` fp16 against fp32 on one real gradient of all 33 matrices. Writes `ns_probe.json`: per GPU and config `tok_s`, `step_s_median`, `optimizer_share`, `skipped_steps`, `loss_last`; and `min_cosine`, `worst_matrix`, `verdict`.
- **Frozen acceptance rule** (in the probe's code and the batch request, before any run): `min_cosine ≥ 0.999`; median step time fp32 / fp16, averaged over the two GPUs, ≥ 1.08; no skipped step and no non-finite loss in the fp16 runs; `|loss_last(fp16) − loss_last(fp32)| ≤ 0.02` on each GPU (the two GPUs' fp32 runs ended 0.004 apart at step 300 in E0 `measured`). `verdict` is `"adoptable"` only if all four hold.

- [ ] **Step 1: Write the failing tests.**
  - `test_orthogonalize_fp16_matches_fp32` (CPU): on 8 random 64×128 matrices, cosine to fp32 ≥ 0.999 and all finite.
  - `test_ns_dtype_flag_recorded`: a CPU smoke run with `--ns-dtype fp16` has manifest `ns_dtype == "fp16"`; `auto` on CPU gives `"fp32"`; `auto` on CUDA is unchanged (unit test of `ns_dtype_for`).
  - `test_ns_probe_verdict_rule`: synthetic records — cosine 0.9989 → not adoptable; speedup 1.07 → not; one skipped step → not; all good → adoptable.
  - `test_ns_probe_kernel_private_and_pinned`: metadata `is_private: true`, the script carries a 40-hex `COMMIT`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Dry run on the Mac**: `python -m bda.proxy.kaggle --ns-probe --dry-run --input data/B0 --work data/runs/ns-probe --device cpu --max-hours 0.75` prints the plan and writes nothing.
- [ ] **Step 6: Commit and open a PR** "Optional: fp16 Newton–Schulz flag and probe (not run)". The batch rows are in Task 9's request.

### Task 7: E6 arm table and source fetchers

**Files:**
- Create: `experiments/E6/arms.yaml`, `src/bda/fetch/extra.py`
- Modify: `atlas/sources.yaml` (sample blocks below), `src/bda/fetch/sample.py` (`.zst` JSON lines), the affected `atlas/cards/*.md` (regenerated)
- Test: `tests/fetch/test_extra.py`, `tests/fetch/test_sample.py`, `tests/atlas/` (registry check)

**Interfaces:**
- Consumes: `Source`, `sample_source`, `load_registry`, `python -m bda.atlas.registry --check atlas/sources.yaml`.
- Produces:
  - `experiments/E6/arms.yaml`, one entry per arm: `id` (`E6-<source id>`), `source`, `lane` (`e6.<source id>`), `split` (`alpha0.3` | `natural` | `single` | `pairs`), `languages`, `target_slice`, `fetch` (`sample` | `hf_files` | `hplt` | `pmindia` | `indian_english`), `status`, `licence`, `included` (bool) and `reason`. **Frozen and posted on #7 before batch E6-1** (Task 9).
  - `_JSON_FILE` in `sample.py` also matches `.jsonl.zst`; decompression through fsspec's `zstd` (add `zstandard` to the `fetch` extra).
  - `extra.hf_file_subset(src: Source, out_dir: Path, *, files: int, lang: str | None, max_chars: int, seed: int = 1234) -> Path`: picks `files` parquet files of the repo by `pools.spread` over the sorted file list at the pinned revision, reads only those, filters `lang_field`, writes a sample like `sample_source` with a manifest (for Sansad: the E1 attempt over all 104 files timed out).
  - `extra.hplt_sample(lang3_script: str, out_dir: Path, *, shards: int = 8, max_chars: int, seed: int = 1234) -> Path`: reads `https://data.hplt-project.org/three/sorted/<lang3_script>.map`, takes `shards` URLs spread evenly over the list (the files are sorted by quality bin, so an even spread does not keep only the best bin), streams each `.jsonl.zst` and stops at its quota; the manifest records the map's sha256 and the URLs.
  - `extra.pmindia_documents(tsv: Path, lang: str, *, pairs_per_doc: int = 32) -> Iterator[tuple[str, str]]`: aligned pairs as documents, each `"<en>\n<xx>"` pair on two lines, 32 consecutive pairs a document (spec: "PMIndia is fed as aligned pairs"). The download URL and file layout of PMIndia v1 (data.statmt.org) are confirmed at run time and written into the registry; not guessed here.
  - `extra.indian_english_docs(out_dir: Path, *, exclude_ids: set[str], tokens: int) -> Path`: FineWeb documents on `.in` hosts drawn as E5's `india_host` draws them, from a seed and offset disjoint from E5's slices, leaving out `exclude_ids` (E5's `spare_ids.json` and both slice id sets).

**The arm table** (status and licence from the atlas; Hub facts read on 24 Dec from the Hub API, `published`):

| Arm | Source (pinned at run time unless given) | Split | Target slice | Included |
|---|---|---|---|---|
| `E6-sangraha-verified` | `ai4bharat/sangraha` verified, rev `8b813c3f…` | alpha0.3, 12 | `indic_mean` | yes (pilot) |
| `E6-sangraha-synthetic` | same repo, synthetic | alpha0.3, 12 | `indic_mean` | yes |
| `E6-indiccorp-v2` | `ai4bharat/IndicCorpV2`, rev `2d7285e6…`; exact-dup screen (three identical-size Hindi files) | alpha0.3, 12 | `indic_mean` | yes |
| `E6-madlad-400` | `allenai/MADLAD-400` `data/<lang>/<lang>_clean_0000.jsonl.gz` only (clean split; ODC-By) | alpha0.3, covered | `indic_mean` | yes |
| `E6-hplt-3` | HPLT 3.0, not on the Hub (data.hplt-project.org; CC0 packaging only, **amber**) | alpha0.3, 12 | `indic_mean` | yes, private dataset only |
| `E6-nemotron-indic-specialized` | `nvidia/Nemotron-Pretraining-Indic-Specialized-v1`, rev `72d7d77a…` (**amber**, mixed CC-BY/CC-BY-SA/GFDL) | alpha0.3, 12 | `indic_mean` | yes, private dataset only |
| `E6-wikipedia-indic` | `wikimedia/wikipedia` `20231101.<lang>`, rev `b04c8d1c…` (**amber**, CC BY-SA); near-dup screen (gu: 53% near duplicates in E1) | alpha0.3, 12 | `indic_mean` | yes, private dataset only |
| `E6-sansad-debates` | `bebhuvan/sansad-debates`, rev `47ace2ce…` (CC0), 8 of 104 files | natural (en, hi) | `india_knowledge` | yes |
| `E6-lok-sabha-qa` | `opensansad/lok-sabha-qa`, rev `3726236b…` (CC-BY-4.0) | natural (en, hi) | `india_knowledge` | yes |
| `E6-supreme-court-judgments` | `overthelex/indian-court-decisions` config `supreme_court`, split `train` (40,044 judgments; card CC-BY-4.0, from AWS Open Data). Not `therajasekhar/…`, whose card says NDSAP | single (en) | `india_knowledge` | yes |
| `E6-pralekha` | `ai4bharat/Pralekha` alignable, rev `4c16a270…`, Indic side only | alpha0.3, 11 (no `as`) | `indic_mean` | yes |
| `E6-pmindia` | PMIndia v1 parallel (CC-BY-4.0), aligned pairs | pairs, alpha0.3 over covered pairs | `indic_mean` | yes, if supply ≥ 10M tokens |
| `E6-wikisource-indic` | `wikimedia/wikisource` `20231201.<lang>` (**amber**, CC BY-SA). hi (443 KB) and bn (12 KB) parquet files are broken on the Hub; the arm uses ta, te, kn, ml, mr, or, as, pa, gu | alpha0.3, covered | `indic_mean` | yes, private dataset only |
| `E6-indian-english` | built from FineWeb `.in` hosts (ODC-By; atlas `hold` only because it had to be built) | single (en) | `en_indian` | yes |
| `E6-project-madurai` | no Hub repo; terms ask to be contacted before online distribution (spec decision 7) | single (ta) | `indic.ta` | **no**, unless the owner clears it |
| `E6-nptel` | `ai4bharat/NPTEL` is BhasaAnuvaad speech-translation data, gated, audio in the same files; NPTEL site terms unverified (`hold`) | – | `math` | **no**, unless the owner clears it |

- [ ] **Step 1: Write the failing tests.**
  - `test_arms_table_valid`: every arm's `source` is in the registry; `included: true` arms are `green` or `amber` (never `red`/`hold`, except `indian-english`, whose build turns it into FineWeb text); every `target_slice` is one of the 18 slices or `indic_mean`/`pooled`; 14 included.
  - `test_sample_reads_zst_jsonl`: a local `.jsonl.zst` fixture samples like its `.jsonl` twin.
  - `test_hf_file_subset_spreads_and_filters` (local parquet fixtures, 10 files): `files=3` reads files 0, 4/5, 9 per `spread`, keeps only `lang_field == "Hindi"`.
  - `test_hplt_spread_over_map`: a fixture map of 20 URLs, `shards=8` picks 8 evenly spaced, first and last included.
  - `test_pmindia_documents_pairs`: 70 pairs → 3 documents of 32, 32, 6 pairs, each line pair `en` then `xx`.
  - `test_indian_english_excludes_e5_ids`: ids in `exclude_ids` never appear.
  - `@pytest.mark.net test_sources_reachable`: `HfApi().dataset_info` resolves every Hub arm at its pinned revision (run once, not in CI).
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement** the fetchers and add sample blocks to the registry: `madlad-400` (`data_files: data/{lang}/{lang}_clean_0000.jsonl.gz`, `text_field: text`), `wikisource-indic` (`lang_configs` for the nine languages), `supreme-court-judgments` (`hf_id: overthelex/indian-court-decisions`, `config: supreme_court`, `text_field: full_text`), `sansad-debates` (`files: 8`), `hplt-3` (`fetch: hplt`, `lang_codes`), `pmindia` (`fetch: pmindia`); pin each new revision with `HfApi().dataset_info(id).sha` and write it. Run the registry check and regenerate cards.
- [ ] **Step 4: Run** the tests, `python -m bda.atlas.registry --check atlas/sources.yaml`, the suite and ruff. Expected: PASS.
- [ ] **Step 5: Commit and open a PR** (Refs #7) "E6: arm table and fetchers". `git commit -m "feat(fetch): E6 arm table; HPLT, PMIndia, file-subset and Indian-English fetchers"`

### Task 8: E6 arm pools, mixes and the E6 `pools.json`

**Files:**
- Create: `src/bda/proxy/arm_pools.py`, `experiments/E6/run_pools.sh`, `experiments/E6/arms/E6-<source>.yaml` (one mix per included arm), `experiments/E6/results/pools.json`, `experiments/E6/NOTES.md` (pools section)
- Test: `tests/proxy/test_arm_pools.py`

**Interfaces:**
- Consumes: Task 7 (arm table, fetchers); Task 4 (`capacity_report`, `refuse_wrapping`); `pools.text_hash`, `pools.contained_in`, `pools.until_tokens`, `pools.shard_texts`, `pools.indic_shares`; `write_shard`, `discover_shards`, `shard_set_sha256`; `load_proxy_tokenizer`; B0's `pools.json` and shards.
- Produces:
  - `ARM_FRACTION = 0.10`, `POOL_MARGIN = 1.1`, `RUN_TOKENS = 99_991_552`.
  - `arm_targets(arm: dict, shares: dict[str, float]) -> dict[str, int]`: pack `<source>.<lang>` (or `<source>` for `single`) → `ceil(POOL_MARGIN × ARM_FRACTION × RUN_TOKENS × share)`, shares renormalised over the arm's languages; `natural` uses the language shares of the sampled documents (recorded).
  - `screen_against_eval(docs: dict[str, str], eval_texts: Iterable[str]) -> tuple[dict[str, str], dict]`: drops a train document whose `text_hash` equals an eval document's, or that holds ≥ 50% of some eval document's distinct 8-word shingles (`contained_in` with the roles swapped: eval documents are the keys, the train document is dropped when it contains one); also exact duplicates inside the pool. Returns kept documents and counts.
  - `build_arm(arm: dict, out: Path, tokenizer: Path, eval_texts: list[str]) -> list[ShardInfo]`: sample (oversampled 1.5× by characters), screen, tokenize until each target, write shards `data/E6/shards/train/<pack>` with `lane = arm["lane"]`, `pack_id = <pack>`; record `words` (whitespace tokens of NFC text) per shard. A language that cannot reach its target gives its share to the arm's other languages (recorded as `short_languages`); an arm whose total stays below `ARM_FRACTION × RUN_TOKENS` is marked `supply_limited` and gets no mix.
  - `write_mix(arm: dict, packs: dict[str, float], out: Path) -> Path`: `name: E6-<source>`; `lanes: {english: 0.495, code: 0.135, math_stem: 0.135, indic: 0.135, e6.<source>: 0.10}`; `exact_lane: indic`; `packs`: B0's `math_stem` and `indic` weights copied verbatim, `e6.<source>` the arm's pack shares.
  - `e6_summary(b0_pools: Path, arms: list[...], out: Path) -> dict`: B0's shard entries copied verbatim (same names and manifest sha256s), plus every arm shard (licence, atlas status, `research_only`, sources and revisions, `words`, screen counts); `shard_set_sha256` for train and eval. The eval set is B0's, unchanged.
  - `data/E6/shards/train` holds **copies** of B0's 16 train shards and the arm shards; `data/E6/shards/eval` copies of B0's 18 eval shards.

**Why this shape:** a lane per arm means B0's mix ignores the extra packs (the sampler only draws lanes the mix names, and each pack's order is seeded by seed, pack and epoch only), so every arm sees B0's documents in B0's order for the shared 90%, and one dataset serves every arm. Scaling all four lanes by 0.9 keeps B0's internal proportions, so an arm differs from B0 only by the swapped source (spec: "10% of the token budget swapped to one source").

- [ ] **Step 1: Write the failing tests.**
  - `test_arm_targets_sum_and_shares`: alpha0.3 over 12 languages sums to ≥ 10,999,071 tokens; Pralekha (11 languages) renormalises without `as`.
  - `test_mix_lanes_and_b0_packs`: the written mix loads, lanes sum to 1 exactly, `packs.indic` equals B0's, and `MixtureSampler` on a fixture with B0 plus two arms' shards builds batches whose `e6.<source>` lane share over 50 steps is 0.10 ± 0.01.
  - `test_b0_order_unchanged_by_extra_packs`: B0's mix on B0's shards and on B0's shards plus arm shards gives identical first 20 batches.
  - `test_arm_pool_disjoint_from_eval` (Review Focus 3): a planted copy of an eval document and a train document that contains 60% of another eval document are both dropped; after the build the decoded train shard and the eval texts share no `text_hash`.
  - `test_short_language_redistributes` and `test_supply_limited_arm_gets_no_mix`.
  - `test_e6_summary_keeps_b0_entries_verbatim`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement**, and `run_pools.sh`: `df -h` guard (≥ 15 GiB), then for each included arm `python -m bda.proxy.arm_pools --arm <id>`, then the summary, then `python -m bda.proxy.capacity --margin 1.1` for every arm mix (expected: no wrap), then the disjointness re-check.
- [ ] **Step 4: Run** the tests, the suite and ruff. Expected: PASS.
- [ ] **Step 5: Build on the Mac**: `caffeinate -ims bash experiments/E6/run_pools.sh`. Expected: 14 arm entries (or fewer, each missing one marked `supply_limited` with its token count), every included arm's lane ≥ 10,999,071 tokens, capacity all `fill ≤ 0.91`, intersection `0`, about 0.3 GB of new shards. Write the NOTES table per arm: packs, tokens, documents, words, words per token, screened-out counts (exact, contained, duplicate), short languages, licence, status — all `measured`, under a setup line. Note there that the tokenizer was trained on E4's corpus (FineWeb-2, among others), so arms differ in words per token and the words-delivered column (Task 10) discloses it.
- [ ] **Step 6: Commit and open a PR** (Refs #7). Commit manifests, mixes and the summary only; never shards or text.

### Task 9: Kaggle E6: driver options, checkpoint curves, the session kernel, and the batch request (prepared, not run)

**Files:**
- Modify: `src/bda/proxy/kaggle.py`, `src/bda/proxy/eval_bpb.py`
- Create: `experiments/E6/kaggle/{e6_session.py,kernel-metadata.json,dataset-metadata.json}`, `experiments/E6/BATCH_REQUEST.md`
- Test: `tests/proxy/test_kaggle.py`, `tests/proxy/test_eval_bpb.py`

**Interfaces:**
- Consumes: Tasks 4, 6 (optional), 8; `run_session`, `plan_session`, `stage_dataset`, `score_run`.
- Produces:
  - `kaggle --mix-dir DIR`: a job's mix is `DIR/<ARM>.yaml` (default unchanged: `<experiments>/<ARM>/mix.yaml`); `--pools` defaults to `DIR/../results/pools.json` when `--mix-dir` is given.
  - Before training, `run_session` calls `capacity_report(job.mix, inputs.pools, tokens=job.tokens)` and `refuse_wrapping` (the job is marked `refused`, the others run).
  - `eval_bpb.score_checkpoint(run_dir: Path, step: int, shards_root: Path, *, device: str, docs_per_slice: int = 100, out_dir: Path | None = None) -> pd.DataFrame`: the checkpoint's model, the first `docs_per_slice` documents of each eval shard in shard order, written to `<run>/eval_curve/step_<step>/` (`docs.csv.gz`, `eval.json` with the doc ids' sha256).
  - `kaggle --curve-steps 4272,5188 --curve-docs 100`: after a run is trained and scored, its two checkpoints are scored on the subset (0.02 h each `estimate`, from E0's 320–350 s for all 9,000 documents `measured`).
  - `kaggle --prune-after-score`: deletes `ckpt_*.pt` of a run only once `run_manifest.json`, `eval/eval.json` and both curve records exist; an unfinished run keeps all its checkpoints. Output per finished run ≈ 0.25 GB (`model.pt` and logs) `estimate`, so a session's output fits the Mac's disk.
  - `kaggle --score-checkpoints <runs root> --curve-steps …` (pilot only): scores B0 s1234 and s1235's kept checkpoints from the attached runs dataset, for B0's own curve.
  - `e6_session.py`: as `b0_session.py`, with `COMMIT` (on `origin/main`), `BATCH` and `SESSION` set only in a copy, `JOBS` keyed by batch and session, `MAX_HOURS = 2.5`, `TOK_S = 12_985`, and **`TORCH_PIN = "2.11.0"`**: if the image's torch is not 2.11.x it runs `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130`, and stops unless `torch.__version__` then starts with `2.11.` (the installed version goes into `environment.json`).
  - `kernel-metadata.json`: private, GPU, internet on (clone and pip only), `machine_shape: NvidiaTeslaT4`, `dataset_sources: ["KAGGLE_USERNAME/bda-e6-shards"]` (+ `bda-b0-runs` for the pilot only).
  - `dataset-metadata.json`: slug `bda-e6-shards`, `isPrivate: true`, licence `other`; `stage_dataset` writes a `README.md` with each shard's licence and the CC BY-SA notices (Wikipedia, Wikisource) and amber notes (HPLT, Nemotron).

**The batches** (`BATCH_REQUEST.md`, built on Task 1's formulas; every hour `estimate` from 12,985 tok/s `measured`):

| Batch | Runs | Sessions | Expected session-h | Ceiling | Week |
|---|---|---:|---:|---:|---|
| L-1 (optional) | fp16 NS probe (Task 6) | 1 | ≤ 0.5 | 1.0 (`-t 3600`) | 1 |
| L-2 (only if adopted) | B0′ seeds 1234, 1235; 1236 and a repeat; then `--fix-delta` into `experiments/B0p` | 2 | 4.7 | 6.0 | 1–2 |
| E6-0 | upload `bda-e6-shards` (≈ 0.55 GB: B0's 0.24 GB + arms) | – | 0 | 0 | 1 |
| E6-1 pilot | `E6-sangraha-verified` 1234 + 1235; B0 s1234/s1235 curve points | 1 | 2.5 | 3.0 | 1 |
| E6-2 | the other six Indic-web arms × 1234, 1235 | 6 | 14.3 | 18.0 | 2 |
| E6-3 | sansad, lok-sabha, supreme-court, pralekha, pmindia, wikisource, indian-english × 1234, 1235 | 7 | 16.7 | 21.0 | 3 |
| E6-4 | seed 1236 of the top 5 (Task 10's rule), after the budget re-walk keeps cut 4 held | 3 | 7.1 | 9.0 | 3–4 |

- Each row is approved on its own, after the row above has landed and been read. E6-2 starts only after the pilot passes: both runs `done`, `check_study experiments` passes with the pilot manifests in `experiments/E6/runs/`, the `e6.sangraha-verified` lane share in `composition.jsonl` is 0.100 ± 0.002 over the run, no pack wrapped (`pack_epochs` all 0 for arm packs), and `analyze --delta` runs end to end.
- The frozen E6 text is posted on #7 **before E6-1** (Step 6).

- [ ] **Step 1: Write the failing tests.**
  - `test_mix_dir_resolves_arm_mix_and_pools`.
  - `test_driver_refuses_wrapping_job` (Review Focus 2): a dry run with an arm whose pool is 8M tokens marks it `refused` with the pack named; other jobs stay planned.
  - `test_score_checkpoint_subset` (CPU, tiny model): 100 documents per slice, ids are the first 100 of each shard, the record names the step.
  - `test_prune_keeps_unfinished_checkpoints`: a done run loses `ckpt_*.pt`, keeps `model.pt`; a run without curve records keeps everything.
  - `test_e6_kernel_pins_b0_torch` (Review Focus 1): the script holds `TORCH_PIN = "2.11.0"`, the cu130 index URL and the stop check; metadata private; `COMMIT` 40-hex.
  - `test_e6_jobs_cover_included_arms_once`: across E6-2 and E6-3 the jobs are every included arm except the pilot's, seeds 1234 and 1235, each once.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run** the suite and ruff. Expected: PASS.
- [ ] **Step 5: Dry runs on the Mac** (nothing written, nothing uploaded), recorded in `BATCH_REQUEST.md`: `python -m bda.proxy.kaggle --dry-run --input data/E6 --mix-dir experiments/E6/arms --jobs <each batch's jobs> --tok-s 12985 --max-hours 2.5`. Expected: one pair per session, every session ≤ 2.5 h, no refusal. Also `--stage-dataset data/kaggle/bda-e6-shards --input data/E6`: expect 34 + (arm shards) × 4 files, the README, the metadata, under 0.6 GB.
- [ ] **Step 6: Post on #7 (frozen before E6-1)**: the included arms and their target slices (Task 7's table), the mix arithmetic (four lanes × 0.9, arm lane 0.10, Indic exact), seeds 1234/1235 and 1236 for the top 5, δ from `experiments/B0/results/delta.json` (sha256), and the rules of Task 10 word for word; and that this replaces the issue's older "B0 seed range" rule with the spec's δ rule, and its "92M proxy" with 58.5M.
- [ ] **Step 7: Commit and open a PR** (Refs #7); it carries the pin, so it **merges with a merge commit**. **Do not push a kernel or create a dataset.**

### Task 10: E6 analysis: the frozen rule, top 5, words delivered, curves, the table and the figure

**Files:**
- Create: `src/bda/proxy/e6.py`, `src/bda/figures/source_value.py`, `experiments/E6/run.sh`
- Test: `tests/proxy/test_e6.py`, `tests/figures/test_source_value.py`

**Interfaces:**
- Consumes: `analyze.compare` output columns (`arm, slice, delta_mean, ci_low, ci_high, seeds, verdict, delta_threshold, note`); `experiments/E6/arms.yaml` (`target_slice`); `pools.json` (`words`, `token_count` per pack); a run's `composition.jsonl` (`pack_tokens` per step).
- Produces:
  - **The E6 rule (spec E6, δ rule; frozen on #7):** an arm **earns its place** if its target row's verdict is `better` (paired-bootstrap 95% CI below 0 **and** −`delta_mean` > δ of that row) and **no other row** (the other 17 slices, `indic_mean`, `pooled`) has verdict `worse`. `agentic_json` counts like every row; the label says when it alone blocks.
  - `label_arms(table: pd.DataFrame, targets: dict[str, str]) -> pd.DataFrame` with `arm, target, target_delta, target_ci_low, target_ci_high, target_verdict, worse_rows, seeds, label`; `label` ∈ `earns`, `earns except agentic_json (flagged)`, `trade-off` (target better, another row worse), `no gain` (target not better, nothing worse), `harms` (target not better, a row worse).
  - `top_five(labels: pd.DataFrame, table: pd.DataFrame) -> list[str]`: the five arms with the most negative `target_delta`, ties broken by `pooled` `delta_mean`; computed from the two-seed table, before any third seed runs.
  - `words_delivered(run_dir: Path, pools: dict, lane: str) -> dict`: tokens the run drew from each pack of `lane` (summed `pack_tokens`) and words = tokens × that pack's words per token; per arm the mean over seeds.
  - `curves(runs_root: Path) -> pd.DataFrame`: per arm, seed, step (4,272, 5,188, final) and slice, bpb on the 100-document subset (the final point taken from the full scoring's rows of those documents).
  - `source_value.py`: a heatmap, arms × 20 rows, colour = `delta_mean / δ` on a diverging scale clipped at ±3, `better`/`worse` cells marked, the target cell outlined; a strip of target-slice deltas with CIs beside it; SVG light and dark plus PNG, as the other figure scripts.
  - `run.sh`: `analyze --runs-dir data/runs/E6 --baseline B0 --delta experiments/B0/results/delta.json --out experiments/E6/results/compare.csv`, then `python -m bda.proxy.e6` writing `labels.csv`, `top5.json`, `words.csv`, `curves.csv`, then the figure.

- [ ] **Step 1: Write the failing tests** (synthetic compare tables):
  - `test_label_earns`: target `better`, nothing `worse` → `earns`.
  - `test_label_agentic_only_flagged`: target better, only `agentic_json` worse → `earns except agentic_json (flagged)`.
  - `test_label_tradeoff_and_harms_and_no_gain`.
  - `test_better_needs_both_ci_and_delta`: CI below 0 but −delta 0.004 < δ 0.005 → not better (uses `analyze.verdict`).
  - `test_top_five_order_and_ties`.
  - `test_words_delivered_from_composition`: two packs, fixture `composition.jsonl` and words per token 0.5 and 0.25 → the expected words.
  - `test_figure_writes_svgs` (`tests/figures`): both SVGs and the PNG exist and name every arm.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run** the suite and ruff. Expected: PASS.
- [ ] **Step 5: Commit and open a PR** (Refs #7) "E6: rule, top 5, words delivered, figure".

### Task 11: E6 batches: run each only after its yes, then results

**Files:**
- Create: `experiments/E6/runs/*.json` (run manifests, Kaggle username replaced by `KAGGLE_USERNAME`), `experiments/E6/results/*`, figures under `figures/`
- Modify: `experiments/BUDGET.md`, `experiments/E6/NOTES.md`, `experiments/E6/BATCH_REQUEST.md` (ticked checklists), `experiments/E0/calibration.json` (only if L-1 runs: `kaggle_t4.ns_probe`)
- Test: `python -m bda.proxy.check_study experiments` (CI); `bash experiments/E6/run.sh` reproduces the committed results.

**Interfaces:** consumes Tasks 1–10; produces the E6 results files named in Task 10.

For **each** batch in Task 9's table, in order (skip L-1/L-2 unless the owner says yes to them):

- [ ] **Step 1: Ask.** Post the batch's row, its ceiling and the budget re-walk (`python -m bda.proxy.budget … --used <actual so far>`) to the owner; wait for a written yes. Before E6-4, the re-walk must still hold cut 4; if it does not, propose cut 4 (no third seeds) instead of the batch.
- [ ] **Step 2: Log** the batch in `BUDGET.md` (expected, ceiling, the yes, the date) and check the quota page.
- [ ] **Step 3: Push** per `BATCH_REQUEST.md` (fresh folder per session from `main`, `git merge-base --is-ancestor <COMMIT> origin/main` first, `-t 10800`). Download each session's output before pushing the next (`df -h` first).
- [ ] **Step 4: Check** each session: `session_report.json` (no failed or refused job), `environment.json` torch `2.11.0+cu130` (or the pinned reinstall), copy manifests into `experiments/E6/runs/` (B0's three from `experiments/M4/runs/` once, as the study's baseline), `python -m bda.proxy.check_study experiments` → 0 errors, gather run folders under `data/runs/E6/<arm>/s<seed>` with B0's three under `data/runs/E6/B0/`.
- [ ] **Step 5: Fill actual hours** in `BUDGET.md` from the quota page.

After E6-3 (two seeds of every arm): `bash experiments/E6/run.sh`; commit `compare.csv`, `labels.csv`, `top5.json`, `words.csv`, `curves.csv` and the figure; post the top 5 on #7 before asking for E6-4. After E6-4: run it again (the top 5 now share three seeds with B0; the `seeds` column says so).

- [ ] **Step 6: NOTES.** `experiments/E6/NOTES.md` "E6 on Kaggle T4 (measured)": the setup line from `compare.json` (per-arm schedules, torch set), the label table, the target-slice and pooled deltas with CIs, words delivered per arm, the figure, the curve figure, a "limits" list (`agentic_json` CI optimistic and its repeat noise of 2δ; 100M-token proxy; arms swap tokens, not words; amber arms' text not public; dropped arms and why; tokenizer-corpus overlap), and hours used against expected.
- [ ] **Step 7: Commit and open a PR** (Closes nothing yet; Refs #7) with the results tables and the review subagent's comments.

### Task 12: Bookkeeping: README status, issues, the number check

**Files:**
- Modify: `README.md` (status line, a "Findings so far" entry for E6, the "What's next" list), `experiments/B0/NOTES.md` (index link to E6)
- Test: none new. Verification: `.venv/bin/pytest -q -m "not net and not slow" && .venv/bin/ruff check .`, `python -m bda.proxy.check_study experiments` (0 errors), and every relative README link resolves to a committed file.

**Interfaces:** consumes every earlier task's results. Produces no code.

- [ ] **Step 1: Issues.**
  - Post Task 1's texts on #1 and #7 (if not posted with Task 1's merge).
  - #7: the results comment (label table, figure link, hours), then close it with the final PR.
  - Create the E18 issue if it does not exist (`gh issue list --search "E18"`), with the spec card, the frozen rule and `experiments/M4/capacity_e18.json`'s sizing (math pool ≥ 21,445,755 tokens at margin 1.1 `estimate`); note on the board that E12–E24 issues from the spec's "Immediately after approval" step 2 are still missing and list them.
  - #6 (E5): link Task 5's PR and its changed cells, if any.
  - #36 (M4 setup): close with a link to this plan's PRs.
- [ ] **Step 2: README.** Status line: "M4: B0 and E6 run on Kaggle T4 (cut order applied: Tier 3 and A5's 31B leg cut); next E13/E14 and E11 branches." The E6 finding: the arms that earn their place and the largest target-slice gain, each number copied from `labels.csv`/`compare.csv`, tagged `measured`, under its setup line, with the figure (light/dark `<picture>`). "What's next" lists the held cuts and the re-walk rule.
- [ ] **Step 3: Independent number check.** A Sonnet-high review subagent rechecks every number added to README, the decision doc and the E6 NOTES against the results files and the budget CLI output. Fix every finding before merge.
- [ ] **Step 4: Commit and open a PR** "README and issues after E6" (Closes #7).

---

**Next plan (after E6 lands):** E13 and E14 arms, E11 core branches from B0's 70M checkpoints (Task 2's provenance and schedule checks in force), E18 with the larger math pool, E15 classifier, E16 extraction audit.

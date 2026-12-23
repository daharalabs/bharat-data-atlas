# E4b, E5 and M4 setup: per-script vocab budgets, filter bias, the proxy pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish the tokenizer decision (E4b), measure whether English-tuned cleaning erases India (E5), and build and validate the whole proxy-training pipeline on the Mac, so that the first Kaggle batch (E0 probe, then B0 × 3 seeds) is ready for the owner to approve. No cloud job runs in this plan.

**Architecture:**
- **E4b** (`bda.tokenizer.budget`, `bda.tokenizer.e4b`): cut every corpus document into the pieces our split pattern makes, sort the pieces into one bucket per script, train one BPE per bucket, and combine the buckets' merge lists into one 262,144-token tokenizer. Each bucket gets a merge budget; the buckets' merges are interleaved at rates set by those budgets. Measure it exactly as E4, then apply #26's frozen rule.
- **E5** (`bda.filters`): re-implement the Gopher and C4 heuristics and wrap the FineWeb-Edu classifier. Score matched slices, then score them again with script-aware versions. Retention tables, the two frozen rules, and a ZWJ/ZWNJ check.
- **M4 setup** (`bda.proxy`): our uint16 shard format, then the D6 mixture sampler, training loop, bpb evaluation and paired-bootstrap analysis, vendored from the owner's own lab code and adapted. Torch Muon/AdamW replaces Team 5's optimizer; the WSD schedule branches from checkpoints. Then a 10M-token Mac smoke run, the Kaggle scripts and a written batch request.

**Tech Stack:** Python 3.12 (uv venv), PyTorch 2.16 (`torch.optim.Muon`, MPS/CUDA/CPU), HF `tokenizers` 0.23, `transformers` (new, only for the FineWeb-Edu classifier), `huggingface_hub`/`datasets` streaming, `pyarrow`, `numpy`, `pandas`, `regex`, `matplotlib`, `pytest`, `ruff`; `gh`; the Kaggle CLI, only to write metadata files. Nothing is pushed to Kaggle.

**Spec:** `docs/specs/2026-12-22-bharat-data-atlas-design.md` (v2). The format and the constraints follow `docs/superpowers/plans/2026-12-22-m0-m2-foundations-atlas-tokenizer.md`. The frozen rules are in issues #26 (E4b) and #6 (E5).

## Global Constraints

- **$0 real money.** Mac first. **No cloud job (Kaggle or Modal) without the owner's explicit approval of that batch**, with its estimated session-hours or credit. This plan *prepares* the Kaggle batches and runs none of them, and uploads no Kaggle dataset.
- **Public repo** `github.com/daharalabs/bharat-data-atlas`.
  - Commits use the repo-local identity `Sourav Dhar <77230460+sourav-dhar@users.noreply.github.com>`.
  - **No AI attribution** in commits, PRs or issues.
  - Never commit lab data, tokens or keys, or private paths (`/Users/...`, `.local`).
- **Numbers.** Every number in a committed table is tagged `measured`, `published` (with link) or `estimate`, under a setup line (what, data, tokenizer sha256, hardware, date), and is reproducible from the experiment's `run.sh`.
- **Course.** It is the primary reference, cited (T#/L#/W#). Never commit verbatim lesson, transcript or widget text; short quotes with credit only.
- **Classmates' code is re-implemented and cited, never pasted.** Team 5's `week2/optim.py` and Team 6's `dataio` are re-implemented, not imported.
- **Vendoring.** Only the owner's own lab code (`teams/01-data-a/mix/proxy/*.py`, read with `git -C <lab checkout> show upstream/main:<path>`) may be vendored. It takes the header `# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/<file> (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).` and, in adapted files, a second line `# Adapted: <one line listing what changed>`.
- **Licences.**
  - Code is Apache-2.0.
  - A data sample is committed only if it is CC0, CC-BY or ODC-By and under 1 MB; otherwise commit the manifest only.
  - Never commit FLORES or benchmark text, or PII strings. Never download IndicSafe. No Kokborok data.
  - The E4/E4b tokenizers are **research use only**, because the xLAM rows are in their corpus.
- **Long Mac jobs** run under `caffeinate -ims`.
- **Memory and disk.**
  - The Mac has 32 GB and a 26 GB limit per job. E4's 327,680 training peaked at 22–25 GB, so only one heavy job runs at a time, with `RAYON_NUM_THREADS=4` for BPE training.
  - 104 GiB of disk was free on 23 Dec. This plan's new data must stay under 25 GB, all under `data/` (git-ignored). Check `df -h` before each run.
- **Language set and fertility** as in the previous plan: `hi bn mr te ta gu ur kn or ml pa as` + `en`, FLORES-200 dev+devtest, `sum(tokens)/sum(units)`.
- **One branch and one PR per task**, with "Closes #n" where an issue closes, the results tables and the review-subagent comments. The owner merges.

## Review Focus

1. **A Kaggle session dies mid-run** (12-hour limit, restart, "save version").
   - Expected: the run resumes from its last periodic checkpoint and ends with the same weights it would have had uninterrupted. A finished run is never re-run.
   - Tests: `test_resume_is_bit_for_bit` (Task 9) and `test_driver_resumes_partial_and_skips_finished` (Task 12).
2. **fp16 on T4 overflows** (inf/NaN loss, GradScaler skipping steps).
   - Expected: the run stops with a clear message, instead of training silently on skipped steps.
   - Test: `test_scaler_skip_guard` (Task 9): 10 skips in a row, or more than 5 and more than 1% of the steps, or one non-finite loss, raises.
3. **Shards, training and evaluation use different tokenizers** (E4's 64K cut against the E4b winner).
   - Expected: refusal by sha256, never a silent run.
   - Tests: `test_discover_refuses_other_tokenizer` (Task 6) and `test_train_refuses_tokenizer_mismatch` (Task 9).
4. **Evaluation documents leak into training pools.** FineWeb contains FineWeb-Edu; E3's code and math documents get reused.
   - Expected: every eval slice is disjoint from every train pool by NFC-text sha256, asserted at build time.
   - Test: `test_eval_disjoint_from_train` (Task 7).
5. **Odd text: ZWJ/ZWNJ, NFD input, empty or whitespace-only documents, documents of one huge line.**
   - Expected: filters return a verdict and never raise or change the text; shards skip empty documents; joiners survive our pipeline.
   - Tests: `test_filters_never_raise_on_empty_or_huge` (Task 3), `test_pipeline_keeps_joiners` (Task 5) and `test_empty_docs_skipped` (Task 6).

---

### Task 1: Budgeted BPE: script buckets, per-bucket training, rate-interleaved combine

**Files:**
- Create: `src/bda/tokenizer/budget.py`
- Modify: `src/bda/tokenizer/train_bpe.py` (rename `_train` to a public `train_raw`, same body, and keep `_train = train_raw` for the existing callers)
- Test: `tests/tokenizer/test_budget.py` (uses the existing `corpus_dir`, `held_out` and `trained` fixtures of `tests/tokenizer/conftest.py`)

**Interfaces:**
- Consumes:
  - `SPLIT_PATTERN`, `SPECIALS`, `save` and `train_raw(documents, vocab_size, min_frequency) -> Tokenizer` from `train_bpe.py`;
  - `read_corpus` and `MANIFEST` from `corpus.py`;
  - `truncate` from `truncate.py`.
- Produces:
  - `BUCKETS: tuple[str, ...] = ("Latin", "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam", "Arabic", "other", "common")`.
  - `piece_bucket(piece: str) -> str`. The first character whose Unicode Script (`regex`) is not Common, Inherited or Unknown names the bucket. A script outside `BUCKETS` gives `"other"`; a piece with no such character gives `"common"`.
  - `split_pieces(text: str) -> list[str]`: the pieces of `pre_tokenizers.Split(Regex(SPLIT_PATTERN), "isolated")` on NFC text.
  - `split_corpus(corpus_dir: Path, out_dir: Path, *, workers: int = 8) -> dict[str, int]`.
    - It writes `out_dir/<bucket>.txt`, **one piece per line** (newlines in a piece escaped as U+2028, as `corpus.py` does), plus a `corpus_manifest.json` that names the buckets as parts, so `read_corpus(out_dir / bucket)` works.
    - It returns the pieces written per bucket.
    - Pieces are lines because joining a bucket's pieces back into text would fuse words whose separator went to another bucket.
  - `train_buckets(bucket_dir: Path, depths: dict[str, int], out_dir: Path, *, min_frequency: int = 2) -> dict[str, Path]`. For each bucket, `train_raw` on that bucket's pieces with `vocab_size = 256 + depths[b]` and no specials, written to `out_dir/<bucket>.json`.
  - `combine(bucket_tokenizers: dict[str, Path], budgets: dict[str, int], vocab_size: int, out: Path, *, specials: list[str] = SPECIALS) -> Path`, with a `budget_report.json` beside `out`. The report holds the tokens taken per bucket, the duplicates skipped, and the buckets exhausted early.
  - `interference(combined: Path, bucket_tokenizer: Path, pieces: list[str]) -> float`: the share of a bucket's pieces whose ids under the combined tokenizer differ from their ids under the bucket's own tokenizer, cut to the same merges.

**The combine order** (the one algorithm the tests do not fix):
```
key(bucket b, i-th new token of b, i = 1, 2, ...) = (i / budgets[b], BUCKETS.index(b))
stream = all buckets' merges in ascending key order, each bucket's own order kept
walk the stream: skip a merge whose token already exists (it counts for nobody);
stop when 256 + tokens == vocab_size - len(specials); then append the specials
```
- Cutting the stream earlier gives every bucket the same fraction of its budget, so `truncate(combine(B, V), v) == combine(B, v)` by construction. The test proves it.
- A bucket whose trained list runs out before the cut raises a `ValueError` naming it, unless its trained tokenizer had fewer merges than its depth (natural exhaustion, which goes in the report).

- [ ] **Step 1: Write the failing tests.**
  - `test_piece_bucket`:
    - `" भारत"` → `"Devanagari"`; `"।"` → `"common"` (the danda is Common); `" AI"` → `"Latin"`; `"ਪੰਜਾਬ"` → `"Gurmukhi"`; `"پاکستان"` → `"Arabic"`; `"😀"` → `"common"`; `"ᱚᱞ"` → `"other"`; `"7"` → `"common"`.
  - `test_pieces_are_fixed_points`: every piece of the `held_out` lines splits to `[piece]`.
  - `test_split_corpus_keeps_every_piece`: the multiset of the bucket files' pieces equals the multiset of `split_pieces` over `read_corpus(corpus_dir)`.
  - `test_combine_exact_size_and_specials_last`: `get_vocab_size(with_added_tokens=True) == V`, and the specials take ids `V-256 … V-1`.
  - `test_combine_truncation_equals_smaller_combine`: `combine(B, 3000)` truncated to 1,500 has the same merges list and the same ids on 200 `held_out` lines as `combine(B, 1500)`.
  - `test_combine_roundtrip`: `decode(encode(x)) == nfc(x)` on Bengali, code and emoji lines.
  - `test_combine_no_cross_script_tokens`: the same check as `test_no_cross_script_tokens`.
  - `test_doubling_a_budget_shifts_allocation`: doubling one bucket's budget at a fixed V raises its count in `budget_report.json` and lowers the tokens on that bucket's held-out pieces.
  - `test_combine_raises_on_shallow_bucket`: the message names the bucket.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/tokenizer/test_budget.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `budget.py`** with the signatures above.
  - The output tokenizer copies its normalizer, pre-tokenizer and decoder from a bucket tokenizer.
  - `split_corpus` runs `split_pieces` in a `multiprocessing` pool over documents and writes through `*.tmp` and rename.
- [ ] **Step 4: Run the tests.** Expected: PASS. Then run the whole suite, `.venv/bin/pytest -q -m "not net and not slow" && .venv/bin/ruff check .`. Expected: all pass.
- [ ] **Step 5: Commit and open a PR** "E4b: budgeted BPE (script buckets, rate-interleaved combine)". `git commit -m "feat(tokenizer): script-bucket BPE with merge budgets"`

### Task 2: E4b run: settings, measurement as E4, the frozen rule, the proxy tokenizer

**Files:**
- Create:
  - `src/bda/tokenizer/e4b.py`, `src/bda/figures/budget_parity.py`;
  - `experiments/E4b/settings.yaml`, `experiments/E4b/run.sh`, `experiments/E4b/NOTES.md`;
  - `experiments/E4b/results/{allocation.csv,settings_rows.csv,decision.json,proxy_tokenizer.json,interference.csv}`.
- Modify: `src/bda/tokenizer/e4.py`. Extract the per-tokenizer body of `sweep` into `measure_tokenizer`, without changing behaviour.
- Test: `tests/tokenizer/test_e4b.py`; extend `tests/tokenizer/test_e4.py`.

**Interfaces:**
- Consumes: Task 1 in full. From `e4`: `domain_sets`, `domain_rows`, `held_out_parts`, `undertrained`, `references`, `token_counts`. From `e2`: `parity_rows`. Also `flores.load_flores`.
- Produces:
  - `e4.measure_tokenizer(path: Path, name: str, sentences: dict, sets: list[dict], held: tuple[dict, dict, dict], o200k: dict) -> tuple[dict, list[dict]]`: the wide row (the same columns as `sweep.csv`, minus `alpha`/`vocab`/`chosen`) and the long rows.
  - `allocation(tokenizer_path: Path, bucket_pieces: dict[str, list[str]]) -> dict[str, int]`. Each non-byte, non-special id goes to the bucket in whose held-out pieces it occurs most; an id never seen goes to `"unseen"`.
  - `budgets_for(setting: dict, base: dict[str, int], total: int) -> dict[str, int]`. The unseen ids are spread in proportion to the buckets. The setting's boosted buckets are multiplied, and the extra is taken from the `take_from` buckets in proportion to `base`. The result sums exactly to `total`; rounding remainders go to the largest bucket.
  - `decide_budgets(base_row: dict, rows: list[dict], *, fall_min: float = 0.03, rise_max: float = 0.01, domain_max: float = 0.01) -> dict` with keys `adopted` (setting name or None), `passing`, `reasons`.
  - `load_proxy_tokenizer(record: Path = Path("experiments/E4b/results/proxy_tokenizer.json"), root: Path = Path(".")) -> tuple[Path, str]`. It returns the local `tokenizer.json` path and its sha256, and raises if the file is missing or its sha256 differs from the record (printing the record's `rebuild` command). **Every M4 task gets the proxy tokenizer through this function.**

**Settings** (`settings.yaml`; frozen and posted on #26 before the run). Every setting:
- is 262,144 tokens in all (256 bytes + 256 `SPECIALS` + merges);
- uses the alpha 0.3 corpus `data/E4/alpha0.3`;
- starts from `base` = `allocation(E4 alpha0.3 tokenizer_262144.json)`.

| Setting | Boosted buckets | Factor | Extra taken from | Role |
|---|---|---|---|---|
| S0 | none | – | – | control: does bucketing alone reproduce E4? Never adoptable |
| S1 | Arabic, Gurmukhi | 1.5 | all other buckets ∝ base | setting |
| S2 | Arabic, Gurmukhi | 2.0 | all other buckets ∝ base | setting |
| S3 | Arabic, Gurmukhi | 2.0 | the 9 other Indic-script buckets only ∝ base | setting: protects code and math |

Bucket depths: `ceil(1.1 × max over settings of budgets[b])`.

**Rule** (#26, frozen; the readings below are posted on #26 before the run):
- Adopt a setting only if all three hold:
  - Urdu and Punjabi parity each **fall by ≥ 0.03** against E4's alpha 0.3, 262,144 row;
  - no other focus language **rises by more than 0.01**. For hi, bn, mr, te, ta, gu, kn, or, ml and as this is parity; for English (parity 1 by definition) it is fertility;
  - code and math tokens per unit **change by less than 1%** (|ratio − 1| < 0.01).
- Comparisons are rounded to 1e-9.
- If several settings pass, the one with the lowest `parity_ur + parity_pa` wins; ties go to the earlier setting. S0 is excluded.

- [ ] **Step 1: Write the failing tests.**
  - `test_measure_tokenizer_matches_committed_row`, in `test_e4.py`, marked `slow`. It needs `data/E4`. `measure_tokenizer` on alpha 0.3 / 262,144 equals the committed `experiments/E4/results/sweep.csv` row in every shared column (floats to 1e-12).
  - `test_budgets_for_sums_to_total_and_boosts`: S2 on a toy base `{Latin: 100, Arabic: 10, Gurmukhi: 10, Bengali: 30, unseen: 2}` with a total of 152 gives Arabic 20 and Gurmukhi 20, and a sum of exactly 152.
  - `test_decide_budgets_clauses`, a synthetic table:
    - ur −0.030 / pa −0.031 / others +0.010 / code +0.9% passes;
    - pa −0.029 fails;
    - bn +0.011 fails;
    - English fertility +0.011 fails;
    - math −1.0% fails ("less than 1%");
    - two passing settings: the lower ur+pa sum is adopted.
  - `test_decide_budgets_never_adopts_control`: S0 passing every clause still gives `adopted is None` when it is the only one that passes.
  - `test_load_proxy_tokenizer_checks_sha`: a wrong sha raises, and the message contains the rebuild command.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/tokenizer/test_e4b.py tests/tokenizer/test_e4.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Refactor `e4.sweep` to call `measure_tokenizer`.** Then implement `e4b.py` with subcommands:
  - `split`: `split_corpus` on `data/E4/alpha0.3` to `data/E4b/buckets`, plus held-out bucket pieces from `held_out_parts` to `data/E4b/held_pieces`;
  - `allocate`: writes `allocation.csv` and the budgets of each setting;
  - `train`: `train_buckets` to `data/E4b/tok/buckets`;
  - `combine`: one tokenizer per setting, to `data/E4b/tok/S<k>_262144.json`;
  - `measure`: writes `settings_rows.csv`, with the E4 baseline row recomputed first and asserted equal to `sweep.csv`, and `interference.csv`;
  - `decide`: writes `decision.json` and `proxy_tokenizer.json`, and draws the figure.
- [ ] **Step 4: Run the tests.** Expected: PASS, the `slow` one included, locally.
- [ ] **Step 5: Post the frozen readings** (settings table, depths rule, the English reading, the tie-break, S0 not adoptable) as a comment on #26 **before** any training: `gh issue comment 26 --body-file <file>`.
- [ ] **Step 6: Memory check before the full run.**
  - Train the Latin bucket on a 0.4 slice first: `RAYON_NUM_THREADS=4 caffeinate -ims /usr/bin/time -l .venv/bin/python -m bda.tokenizer.e4b train --only Latin --fraction 0.4`.
  - Extrapolate linearly from E4's slices table. Expected: the full Latin bucket (≈ 1.8 G characters) under 20 GB [estimate].
  - If the extrapolation is over 24 GB, train the Latin bucket with `min_frequency=3`, record that in NOTES, and use the same `min_frequency` for every bucket.
- [ ] **Step 7: Run** `caffeinate -ims experiments/E4b/run.sh` (split ≈ 1 h, trainings ≈ 20–30 min in sequence, measure ≈ 10 min [estimate]).
  - Expected output: `baseline row reproduces E4`, four settings rows, and `adopted: S<k>` or `adopted: none`.
  - The proxy tokenizer is `truncate(winner, 65_536)`. With no winner it is E4's alpha 0.3 65,536 cut (sha256 `ff8846215575595609d5554d597fe60dd5c2577c8469b728421f688e43fd52f6`).
  - `proxy_tokenizer.json` records: `source`, `vocab: 65536`, `sha256`, `bytes`, `eos_id` (= id of `<|endoftext|>`), the rebuild command, and its 64K fertility, parity, code and math rows (measured, with `measure_tokenizer`).
- [ ] **Step 8: NOTES and figure.**
  - `e4b_parity_{light,dark}.svg`: per-language parity, E4 baseline against S0–S3, with the 1.25 line.
  - NOTES carries: setup line; allocation table (E4 alpha 0.3, 262K, by bucket); settings table with every rule column; interference per bucket (flag any bucket over 1%); S0 against E4 (if any language differs by more than 0.01, say that bucketing itself moves the numbers); memory table; the decision traced to the rule.
  - Expected arithmetic, as an estimate to check: Urdu needs about 2.3% fewer tokens and Punjabi about 2.3% for a 0.03 parity drop; the shared 327,680 training gave 1.6% and 2.5%.
- [ ] **Step 9: Record the vocabulary decision on #5.**
  - If a setting was adopted: "262,144 at alpha 0.3 with budgets S<k>". Still not chosen by the E4 rule; say which E4 clauses it now meets.
  - Otherwise: "262,144 at alpha 0.3, shared BPE", the post-hoc recommendation, unchanged.
  - Commit and open a PR (Closes #26).

### Task 3: E5 heuristic filters, English-original and script-aware

**Files:**
- Create: `src/bda/filters/__init__.py`, `src/bda/filters/heuristics.py`
- Test: `tests/filters/test_heuristics.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Verdict: keep: bool; failed: tuple[str, ...]`, with rule names such as `"stop_words"`, `"mean_word_length"`, `"dup_line_frac"` and `"terminal_punct_sentences"`.
  - `@dataclass(frozen=True) class LangProfile`, fields:
    - `name: str`, `stop_words: frozenset[str]`, `terminal_punct: tuple[str, ...]`;
    - `word_length: Literal["codepoints", "graphemes"]`, `alpha_word: Literal["ascii_alpha", "letters_marks"]`.
  - `ENGLISH = LangProfile("en", frozenset({"the", "be", "to", "of", "and", "that", "have", "with"}), (".", "!", "?", '"'), "codepoints", "ascii_alpha")`.
  - `script_aware(lang: str, stop_words: Iterable[str]) -> LangProfile`.
    - Terminal punctuation: `(".", "!", "?", '"', "।", "॥", "۔", "؟")`.
    - Word length in grapheme clusters (`regex` `\X`).
    - A word counts as alphabetic if it has a `\p{L}` or `\p{M}` character.
  - `derive_stop_words(texts: Iterable[str], k: int = 8) -> list[str]`: the k most frequent NFC, lower-cased whitespace words, ties broken alphabetically.
  - `gopher_quality(text: str, profile: LangProfile = ENGLISH) -> Verdict`
  - `gopher_repetition(text: str, profile: LangProfile = ENGLISH) -> Verdict` (the profile matters only for word splitting)
  - `c4_quality(text: str, profile: LangProfile = ENGLISH) -> Verdict` (document level; a document fails if fewer than 5 sentences remain)
  - `THRESHOLDS: dict[str, float | int | tuple]`

**Thresholds.** Copy them from datatrove (Apache-2.0) at a pinned commit, read on GitHub, nothing installed:
- files `src/datatrove/pipeline/filters/{gopher_quality_filter,gopher_repetition_filter,c4_filters}.py`;
- cite datatrove, Rae et al. 2021 (Gopher, App. A) and Raffel et al. 2020 (C4).

Expected defaults; where datatrove differs, datatrove wins and the test follows it:
- **Gopher quality:** words 50–100,000; mean word length 3–10; symbol-to-word ratio ≤ 0.1 (`#`, `...`, `…`); bullet-start lines ≤ 0.9; ellipsis-end lines ≤ 0.3; words with an alphabetic character ≥ 0.8; stop words ≥ 2.
- **Gopher repetition:**
  - duplicate line fraction ≤ 0.3; duplicate paragraph fraction ≤ 0.3; duplicate line characters ≤ 0.2; duplicate paragraph characters ≤ 0.2;
  - top n-gram character share (2: 0.20, 3: 0.18, 4: 0.16);
  - duplicated n-gram character share (5: 0.15, 6: 0.14, 7: 0.13, 8: 0.12, 9: 0.11, 10: 0.10).
- **C4:**
  - keep only lines that end in terminal punctuation and have ≥ 3 words;
  - drop lines that contain "javascript" or a cookie/policy phrase;
  - a document fails if it contains "lorem ipsum" or "{", or has a word over 1,000 characters, or keeps fewer than 5 sentences.
  - Sentences are counted by terminal punctuation, not nltk punkt; record that simplification.
  - The bad-words list is left out (English only; recorded).

- [ ] **Step 1: Write the failing tests.** Fixture text is written in the test, never from FLORES or a benchmark.
  - `test_thresholds_match_datatrove`: `THRESHOLDS` equals the recorded values.
  - `test_stop_word_rule_drops_hindi_under_english`: a ≈ 120-word Hindi paragraph fails `stop_words` under `ENGLISH` and keeps under `script_aware("hi", ["है", "के", "में", "की", "और", "से", "को", "का"])`.
  - `test_c4_danda_lines`: 6 Bengali sentences ending in "।" fail `c4_quality` under `ENGLISH` (no terminal punctuation, so fewer than 5 sentences) and keep under the script-aware profile.
  - `test_word_length_graphemes`: a Malayalam word of 14 code points and 6 graphemes is "long" under `ENGLISH` and not under script-aware.
  - `test_repetition_flags_duplicated_lines`: 10 lines, 4 identical, give `"dup_line_frac"` in `failed`.
  - `test_filters_never_raise_on_empty_or_huge` (Review Focus 5):
    - `""`, `"   \n"` and one 2 MB line return a `Verdict` (empty: `keep=False` with `"min_words"`) and do not raise;
    - no filter changes its input (`id`-equal string, same contents).
  - `test_derive_stop_words_deterministic`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/filters -q`. Expected: FAIL.
- [ ] **Step 3: Implement `heuristics.py`.** English-original word splitting is whitespace split; record that datatrove uses a word tokenizer.
- [ ] **Step 4: Run.** Expected: PASS; ruff clean.
- [ ] **Step 5: Commit and open a PR** (refs #6). `git commit -m "feat(filters): Gopher and C4 heuristics, English and script-aware"`

### Task 4: E5 slices, FineWeb-Edu classifier, retention, calibration and rules

**Files:**
- Create: `src/bda/filters/edu.py`, `src/bda/filters/e5.py`, `experiments/E5/slices.yaml`
- Modify: `pyproject.toml` (extra `filters = ["transformers"]`; floor `torch>=2.9`, needed for `torch.optim.Muon` in Task 9)
- Test: `tests/filters/test_e5.py`, `tests/filters/test_edu.py`

**Interfaces:**
- Consumes: Task 3; `bda.fetch.sample.sample_source` and `read_sample`; `bda.atlas.registry.load_registry`; `bda.audit.script.script_purity`.
- Produces:
  - `EDU_ID = "HuggingFaceFW/fineweb-edu-classifier"`, `EDU_REVISION = "284663cbb2dabf9bda30d8f8cc49601251ee1631"` (Apache-2.0; checked on 23 Dec).
  - `EduClassifier(device: str = "mps", batch: int = 32, max_length: int = 512)` with `.scores(texts: list[str]) -> np.ndarray` (float32 regression scores).
  - `int_score(score: float) -> int`, which is `int(round(max(0.0, min(score, 5.0))))`. That is Python's round, as in FineWeb-Edu's own code. The default keep rule is `int_score ≥ 3`.
  - `india_host(url: str) -> bool`. True when the URL's host is `in` or ends in `.in`. That covers `co.in`, `gov.in`, `nic.in`, `ac.in` and `org.in`. It is a dot-boundary suffix test.
  - `draw_slices(cfg: dict, out: Path) -> dict[str, Path]`: one parquet per slice (`doc_id, text, slice, lang, register, pair_id, half`) plus manifests.
  - `retention_table(scores: pd.DataFrame) -> pd.DataFrame`, columns `slice, lang, register, filter, variant (original|script_aware), threshold, n_docs, kept, retention, chars_retention, ci_low, ci_high` (Wilson 95%).
  - `calibrate_thresholds(en_retention_a: float, xx_scores_a: dict[str, np.ndarray]) -> dict[str, float]`.
    - `en_retention_a` is English's half-A retention under the default rule (`int_score ≥ 3`).
    - For each language, the score threshold (searched over that language's unique half-A scores) whose half-A retention is closest to `en_retention_a`. Ties go to the higher (stricter) threshold.
  - `material_bias(ret: float, ret_global_en: float, points: float = 15.0) -> bool`: `ret_global_en - ret >= points/100`. This is issue #6's frozen rule.
  - `recipe_acceptable(ret: float, ret_en_matched: float, points: float = 5.0) -> bool`: `abs(ret - ret_en_matched) <= points/100`. This is the spec's E5 rule, applied at matched quality only.

**Slices** (`slices.yaml`; revisions pinned; seed 1234):

| Slice | Source | Docs | Register | Notes |
|---|---|---|---|---|
| `pralekha.<xx>` + `pralekha.en.<xx>` | `ai4bharat/Pralekha` config `train`, splits `eng_{ben,guj,hin,kan,mal,mar,ori,pan,tam,tel,urd}` (`src_txt`/`tgt_txt`), rev `4c16a270…` | 1,000 pairs per language | government (PIB) | **matched quality**: the same document in English and the Indic language. `pair_id = sha256(src_txt)[:16]`, `half = A if int(pair_id, 16) % 2 == 0 else B`. 11 languages, no Assamese |
| `indic_web.<lang>` | `HuggingFaceFW/fineweb-2` **test** split, rev `af9c1333…` | 2,000 per language, 12 languages | web | already passed FineWeb-2's own language-tuned filters |
| `en_global` | `HuggingFaceFW/fineweb` `sample/10BT`, rev `9bb295dd…`, columns `text,url` only | 2,500 docs with `not india_host(url)` | web | 2,000 for E5; the other 500 go to Task 7's eval |
| `en_indian` | same stream, `india_host(url)` | 2,500 | web | "English pages served from Indian domains": not proof of Indian authorship; say so. Scan stops at 3,000,000 rows; record the rows scanned |
| `en_parliament` | E1's `lok-sabha-qa` sample, documents with Latin `script_purity ≥ 0.9` | 2,000 | parliament | Indian-English, formal |
| `hinglish` | E1's `hinglish-everyday` sample | 2,000 | conversational | E20's romanized row |
| `stopwords.<lang>` | FineWeb-2 test split, documents not in `indic_web` | 2,000 per language | – | only for `derive_stop_words` |

- [ ] **Step 1: Write the failing tests.**
  - `test_india_host`: true for `https://www.example.co.in/x`, `http://abc.nic.in` and `https://site.in`. False for `https://india.com`, `https://linkedin.com/in/x`, `https://in.gov.example.org` and a URL with no host.
  - `test_int_score_rounding`: 2.5 → 2, 3.5 → 4, −1 → 0, 7 → 5.
  - `test_calibrate_matches_english_retention`:
    - `en_retention_a = 0.5` and a language whose scores are uniform on [0, 4] give a threshold within 0.05 of 2.0;
    - ties pick the higher threshold.
  - `test_material_bias_boundary`: 15.0 points below → True, 14.99 → False.
  - `test_recipe_acceptable_boundary`: 5.0 points → True, 5.01 → False, symmetric.
  - `test_pair_halves_deterministic`: same input, same halves; and half A is 40–60% of 1,000 synthetic ids.
  - `test_edu_classifier_smoke`, marked `net` and `slow`: two short English documents give a shape (2,) and finite scores.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/filters -q -m "not net"`. Expected: FAIL.
- [ ] **Step 3: Implement `edu.py` and `e5.py`.**
  - The classifier loads `AutoTokenizer`/`AutoModelForSequenceClassification` at `EDU_REVISION`, truncates at 512 tokens and runs in fp32 on MPS. Record that Indic text largely becomes `[UNK]` under its English WordPiece vocabulary; that is part of the finding.
  - `draw_slices` streams with column projection (`text`, `url`) and writes atomically.
- [ ] **Step 4: Run** `.venv/bin/pytest tests/filters -q`, the `net` test included, once with network. Expected: PASS.
- [ ] **Step 5: Commit and open a PR** (refs #6).

### Task 5: E5 run, script-aware fix, ZWJ/ZWNJ check, figure, decision

**Files:**
- Create:
  - `src/bda/filters/zw.py`, `src/bda/figures/filter_bias.py`;
  - `experiments/E5/run.sh`, `experiments/E5/NOTES.md`;
  - `experiments/E5/results/{retention.csv,thresholds.json,stopwords.json,zw.csv,decision.json,manifests/}`.
- Test: `tests/filters/test_zw.py`

**Interfaces:**
- Consumes: Tasks 3–4; `load_proxy_tokenizer` (Task 2) for the token counts in the ZW check; `bda.audit.text.normalise`; `read_corpus`.
- Produces:
  - `strip_zw(text: str) -> str`: removes U+200B, U+200C and U+200D only. It stands in for the course widget's `clean_text` (W17; audit contradiction 5) and is used only for the comparison; our pipeline never applies it.
  - `zw_report(texts: Iterable[str], tokenizer: Tokenizer) -> dict` with keys:
    - `docs`, `docs_with_zwnj_share`, `docs_with_zwj_share`, `zwnj_per_mchar`, `zwj_per_mchar`, `zwsp_per_mchar`, `words_with_joiner_share`;
    - `tokens_before`, `tokens_after_strip`;
    - `words_merged_after_strip`: distinct words that become equal to another distinct word once stripped.
  - `decision.json`: per (filter, variant, slice, lang), the retention, `material_bias` against `en_global`, and, on Pralekha half B only, `recipe_acceptable` against `pralekha.en` half B.

**Frozen operational definitions** (posted on #6 before the run):
- "Same threshold": the filter's own default (edu `int_score ≥ 3`; heuristics all rules at datatrove defaults).
- "Matched quality": Pralekha pairs. Thresholds are calibrated on half A and reported on half B.
- The script-aware heuristic profile uses stop words derived from `stopwords.<lang>`.
- The script-aware classifier uses per-language thresholds from `calibrate_thresholds`.
- "Retention": the share of documents kept. The share of characters kept is reported beside it.
- E15's classifier row is added when E15 lands. IndicLID is not used: native-script routing uses `script_profile`, and romanized routing waits for E20.

- [ ] **Step 1: Write the failing tests.**
  - `test_strip_zw_removes_only_200b_to_200d`: U+200E, U+200F and U+2060 are untouched.
  - `test_zw_report_counts`: a fixture with a Malayalam chillu written NA + VIRAMA + ZWJ and an Urdu word with a ZWNJ gives exact counts; `words_merged_after_strip` counts a planted pair.
  - `test_pipeline_keeps_joiners` (Review Focus 5): U+200C and U+200D survive `normalise`, the `sample_source` NFC step (local parquet fixture), `read_corpus`, and the proxy tokenizer's encode-then-decode.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Post the frozen definitions on #6** (`gh issue comment 6 --body-file <file>`) before Step 6.
- [ ] **Step 6: Run** `df -h`, then `caffeinate -ims experiments/E5/run.sh`.
  - Steps of the script: draw the slices (it prints the rows scanned and the bytes downloaded; the expected download is under 10 GB [estimate]), derive the stop words, score the edu classifier on MPS, the heuristics in both variants, calibration, retention, decision, ZW report per language, figure.
  - Expected: `retention.csv` has one row per (slice, lang, filter, variant); `decision.json` is written; a summary line counts material-bias rows before and after the fix.
- [ ] **Step 7: Figure and NOTES.**
  - `figures/e5_filter_bias_{light,dark}.svg`: retention per language (rows) for edu, Gopher and C4, original against script-aware, with the `en_global` reference line and a band 15 points below it.
  - NOTES carries: setup line (data revisions, classifier revision, Mac, date); the slice definitions, including the honest Indian-English definition; retention tables; the matched-quality (Pralekha half B) table with both rules; the ZW table; the Hinglish row for E20.
  - Limits: FineWeb and FineWeb-2 were already filtered by their pipelines, so this measures a second pass; the classifier sees only the first 512 tokens; the C4 sentence count is approximate.
  - Three plain findings, and the course link: W15's illustrative curve, now replaced by measured numbers; L158–162; T453; T455.
- [ ] **Step 8: Commit and open a PR** (Closes #6).

### Task 6: M4 issue and our shard format

**Files:**
- Create: `src/bda/proxy/shards.py`
- Test: `tests/proxy/test_shards.py`

**Interfaces:**
- Consumes: `load_proxy_tokenizer` (Task 2).
- Produces the format `bda-shard-v1`, four files per shard:
  - `<stem>.bin`: little-endian uint16, each document's tokens followed by EOS;
  - `<stem>.idx.npy`: int64 offsets, `doc_count + 1` of them, starting at 0;
  - `<stem>.docs.parquet`: `doc_id` (str), `n_tokens` (int32, EOS included), `n_bytes` (int64, the sum of the byte lengths of the text tokens, which equals the UTF-8 bytes of the NFC text), `source_id`, `lang`;
  - `<stem>.json`: `schema: "bda-shard-v1"`, `pack_id`, `lane`, `split` (`train`|`eval`), `slice`, `tokenizer_sha256`, `vocab_size`, `eos_id`, `token_count`, `doc_count`, `bin_sha256`, `sources` (sample manifest sha256s and revisions), `created_utc`.
- Functions and types:
  - `write_shard(docs: Iterable[tuple[str, str]], tokenizer_path: Path, out_stem: Path, *, pack_id: str, lane: str, split: str, source_id: str, lang: str | None, slice_name: str | None = None, max_tokens: int | None = None) -> ShardInfo`. `docs` yields `(doc_id, text)`. It encodes with `encode_batch_fast(add_special_tokens=False)` and refuses any id ≥ 65,536. Empty or whitespace-only documents are skipped and counted. All files are written through `*.tmp`, the manifest last.
  - `@dataclass(frozen=True) class ShardInfo: stem: Path; pack_id: str; lane: str; split: str; slice: str | None; token_count: int; doc_count: int; tokenizer_sha256: str; manifest_sha256: str`.
  - `open_shard(info: ShardInfo) -> tuple[np.memmap, np.ndarray]`.
  - `discover_shards(root: Path, split: str, tokenizer_sha256: str) -> list[ShardInfo]`, sorted by stem. It refuses another tokenizer sha256, duplicate stems and missing sibling files.
  - `shard_set_sha256(shards: list[ShardInfo]) -> str`: sha256 of the sorted `"<stem> <manifest_sha256>\n"` lines.

- [ ] **Step 1: Create the M4 setup issue.**
  - `gh issue create --title "M4 setup · proxy pipeline on the Mac and the first Kaggle batch (prepared, not run)" --milestone "M4 Ablations" --label infra,compute:mac,compute:kaggle,tier-1`.
  - The body holds a checklist of Tasks 6–13, the B0 mix, the δ rule (spec, "Noise band δ") and the line "no Kaggle run without the owner's approval of the batch".
  - Record the issue number; later PRs say "Refs #<n>" and the last one says "Closes #<n>".
- [ ] **Step 2: Write the failing tests.**
  - `test_roundtrip_tokens_and_offsets`: 3 documents in, memmap slices equal the ids plus EOS.
  - `test_n_bytes_is_utf8_of_nfc_text`: Bengali, emoji and code documents.
  - `test_refuses_ids_above_uint16`: a fixture tokenizer with a special at id 70,000.
  - `test_atomic_write_leaves_no_files_on_error`: an exception mid-iteration leaves no `<stem>.*`.
  - `test_discover_refuses_other_tokenizer` (Review Focus 3).
  - `test_empty_docs_skipped` (Review Focus 5): `""` and `" \n"` are not written, and the manifest's `skipped_empty == 2`.
- [ ] **Step 3: Run.** Expected: FAIL. **Step 4: Implement.** **Step 5: Run.** Expected: PASS.
- [ ] **Step 6: Commit and open a PR** (Refs the M4 issue).

### Task 7: B0 training pools and held-out evaluation slices

**Files:**
- Create: `src/bda/proxy/pools.py`, `experiments/B0/pools.yaml`, `experiments/B0/run_pools.sh`, `experiments/B0/NOTES.md` (pools section), `experiments/B0/results/pools.json`
- Modify: `atlas/sources.yaml`. Add a `sample` block to `pes2o`: config `v2`, split `train`, `text_field: text`, revision `636a503e44a3ca1b58e01fb61eab0825cd574de0`; confirm the config name from the card at run time.
- Test: `tests/proxy/test_pools.py`

**Interfaces:**
- Consumes: Task 6; `india_host` and `draw_slices` output (`en_global` and `en_indian`: the 500 extra documents of each; Task 4); `sample_source`; `load_proxy_tokenizer`; E4's pools (`data/E4/pool/*.txt`, read with the U+2028 rule) and corpus manifest; E3's documents (`data/E3`).
- Produces:
  - `indic_shares(e4_manifest: Path) -> dict[str, float]`: the alpha 0.3 Indic part shares of E4's corpus, renormalised to sum to 1.
  - `build_train_pools(cfg: dict, tokenizer_path: Path, out: Path) -> list[ShardInfo]`.
  - `build_eval_slices(cfg: dict, tokenizer_path: Path, train_hashes: set[str], out: Path) -> list[ShardInfo]`.
  - `text_hash(text: str) -> str`: sha256 of NFC text with whitespace collapsed.
  - `india_knowledge(article: dict, places: list[str]) -> bool`: the first paragraph contains "India" or a place name.
  - Shards under `data/B0/shards/{train,eval}/`.

**Train pools** (`pools.yaml`). B0 is English web 55 / code 15 / math-STEM 15 / Indic 15 (spec decision 8). One 100M-token run needs 55/15/15/15M tokens; pools hold 1.1× that, so one epoch per seed:

| Lane | Pack | Tokens | Text from |
|---|---|---:|---|
| english | `fineweb-edu` | 60.5M | `data/E4/pool/en.txt` |
| code | `code` (8 languages, equal) | 16.5M | `data/E4/pool/code.*.txt` |
| math_stem | `finemath` | 8.25M | `data/E4/pool/math.txt` |
| math_stem | `pes2o` | 8.25M | new `sample_source(pes2o)` sample, about 40M characters |
| indic | `fineweb-2.<lang>` × 12 | 16.5M × `indic_shares` | `data/E4/pool/<lang>.txt` |

- Tokenizer-training overlap with these pools does not bias bpb comparisons between arms; say so in NOTES.
- About 111M tokens, about 222 MB.

**Eval slices** (split `eval`; 500 documents each; a document is scored in full; 18 slices, 9,000 documents):
- `indic.<lang>` × 12: FineWeb-2 test split, disjoint from E5's `indic_web` and `stopwords`.
- `en_global`, `en_indian`: Task 4's spare 500.
- `india_knowledge`: `wikimedia/wikipedia` `20231101.en`, rev `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, with the 36 states and UTs listed in `pools.yaml`. CC BY-SA: the text is not committed to the public repo; it is uploaded only to the private Kaggle dataset, with licence notices, in batch 0 after owner approval.
- `code`: E3's code documents, equal over its 8 languages.
- `math`: E3's FineMath documents.
- `agentic_json`: E3's xLAM calls (research use, eval only).
- IPI comes in M5.

- [ ] **Step 1: Write the failing tests.**
  - `test_indic_shares_sum_to_one_and_cover_12`.
  - `test_eval_disjoint_from_train` (Review Focus 4): a planted document present in a train pool is dropped from the eval slice, and the build asserts an empty intersection.
  - `test_india_knowledge_first_paragraph_only`: "India" only in paragraph 2 gives False.
  - `test_pool_stops_at_target_tokens`.
  - `test_slices_have_500_docs_or_fail_loudly`: a source with too few documents raises, naming the slice.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Build** with `df -h` first, then `caffeinate -ims experiments/B0/run_pools.sh`.
  - Expected: `pools.json` lists 16 train shards (≈ 111M tokens, each lane at least its target) and 18 eval shards, all with the proxy tokenizer's sha256.
  - The intersection check prints `0`.
  - Write the NOTES table: tokens, documents and bytes per pack and slice, tagged measured.
- [ ] **Step 6: Commit and open a PR** (Refs the M4 issue). Only manifests are committed, never shards.

### Task 8: Mixture sampler (vendored from D6, adapted)

**Files:**
- Create: `src/bda/proxy/mixture.py`, `experiments/B0/mix.yaml`
- Test: `tests/proxy/test_mixture.py`. The D6 `tests/` that cover the sampler may be vendored with the header, with imports changed.

**Interfaces:**
- Consumes: `ShardInfo`, `open_shard` and `discover_shards` (Task 6); `indic_shares` (Task 7).
- Source: D6 `mixture.py` (644 lines; pieces, lane quota debt, the exact lane, deficit pack scheduling, seeded per-pack permutations, segment ids).
- Adapted:
  - lanes come from the mix file instead of the fixed `LANES`;
  - the exact lane is named by `exact_lane`, with its share from the file;
  - pack weights inside a lane come from `packs:` (default: by token count);
  - Team 6's reader is replaced by `bda.proxy.shards`;
  - per-document weights and the Indic split csv are dropped;
  - pack cursors are added.
- Produces:
  - `@dataclass(frozen=True) class MixWeights: name: str; lanes: dict[str, float]; exact_lane: str | None; packs: dict[str, dict[str, float]]; sha256: str; path: str`.
  - `load_mix(path: Path) -> MixWeights`. Lane weights must sum to 1 within 1e-9 and be ≥ 0.
  - `@dataclass class Batch`: `inputs`, `targets` and `seg`, each int64 `(rows, seq_len)`, plus `lane_tokens: dict[str, int]` and `pack_tokens: dict[str, int]`.
  - `MixtureSampler(shards: list[ShardInfo], mix: MixWeights, *, seed: int, rows: int, seq_len: int, bos_id: int, eos_id: int, start_cursors: dict[str, tuple[int, int]] | None = None)`, with methods `.next_batch() -> Batch`, `.pack_cursors() -> dict[str, tuple[int, int]]` (epoch, position) and `.summary() -> dict`.
  - `fast_forward(sampler: MixtureSampler, steps: int) -> None`.
  - BOS and EOS are both the id of `<|endoftext|>`; our `SPECIALS` have no separate BOS.

`experiments/B0/mix.yaml` (frozen; posted on the E6 issue #7 in Task 12 before any run):
```yaml
name: B0
lanes: {english: 0.55, code: 0.15, math_stem: 0.15, indic: 0.15}
exact_lane: indic          # every batch: floor of the cumulative 15% target
packs:
  math_stem: {finemath: 0.5, pes2o: 0.5}
  indic: {}                # filled by indic_shares(): E4's alpha 0.3 shares, written out as numbers
```

- [ ] **Step 1: Write the failing tests** on synthetic shards written with `write_shard` and a tiny fixture tokenizer.
  - `test_exact_lane_every_batch`: with rows 16 × seq_len 1,024 and indic 0.15, each batch has 2,457 or 2,458 indic tokens, and the cumulative count equals the floor of `0.15 × 16,384 × t`.
  - `test_piece_lanes_delivery_bounds`: over 200 steps at `seq_len` 1,024, 64 and 32, with k piece lanes (all but the exact one), every piece lane has `0 ≤ taken − target < seq_len` and `−(k−1) × seq_len < delivered − target < seq_len`. (The first text, delivered within `seq_len` of the target, was a plan-text error; the sampler does not have that bound.)
  - `test_same_seed_same_batches` / `test_other_seed_other_batches`.
  - `test_pack_order_independent_of_mix`: the same seed with two mixes gives the same document order inside each pack.
  - `test_start_cursors_continue_pack_order`: sampler A with B0, fast-forwarded 50 steps; sampler B with another mix and `start_cursors=A.pack_cursors()`. The next documents of each shared pack in B are the ones A would draw next.
  - `test_segments_never_cross_documents`.
  - `test_missing_pack_refused` / `test_weights_must_sum_to_one`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Vendor and adapt.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and open a PR** (Refs the M4 issue).

### Task 9: Training loop: torch Muon/AdamW, WSD with branching, fp16/bf16, checkpoints and resume

**Files:**
- Create: `src/bda/proxy/train.py` (vendored from D6 `train_proxy.py`, adapted)
- Test: `tests/proxy/test_train.py`

**Interfaces:**
- Consumes: `ProxyLM`, `ModelConfig` and `autocast_ctx` (vendored `model.py`, unchanged); Task 8; Task 6; `load_proxy_tokenizer`.
- Adapted from D6:
  - Team 5's optimizer becomes `torch.optim.Muon` + `torch.optim.AdamW` (re-implemented grouping; same numbers);
  - the 5%/10% WSD becomes the spec's WSD;
  - added: fp16 + GradScaler, checkpoints, resume, branch;
  - dropped: doc weights and the heldout_v1 scorer (Task 10 replaces it).
- Produces:
  - `STEP_TOKENS = 16 * 1024`.
  - `OPTIM = {"muon_lr": 0.006, "adamw_lr": 0.001, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0, "momentum": 0.95, "nesterov": True, "ns_steps": 5, "warmup_frac": 0.05, "decay_start_frac": 0.85}`.
  - `GRAD_CLIP = 1.0`.
  - `build_optimizers(model, ns_dtype) -> tuple[torch.optim.Muon, torch.optim.AdamW]`. Muon with `adjust_lr_fn="original"` (√max(1, rows/cols), as D6's Muon) takes **every 2D parameter, the tied embedding included**, as D6 did. AdamW takes the 0D and 1D parameters. torch's Muon always runs Newton–Schulz in bf16, so ours (`bda.proxy.muon`, a subclass) takes `ns_dtype`: bf16 where the device has its own (MPS, CUDA ≥ Ampere), where it is torch's code, and fp32 elsewhere (T4), with the same rates, Nesterov and scaling. The manifest records it; Task 12's probe compares the two on real gradients.
  - `lr_scale(step: int, *, total_steps: int, warmup_steps: int, decay_start: int) -> float`: `step / warmup_steps` up to the warmup, 1.0 until `decay_start`, then `(total_steps - step) / (total_steps - decay_start)`, which reaches 0.0 at `total_steps`.
  - `schedule_for(total_tokens: int) -> dict` gives `total_steps = total_tokens // STEP_TOKENS`, `warmup_steps = max(1, round(0.05 * total_steps))`, `decay_start = round(0.85 * total_steps)`, and `checkpoint_steps = [round(70e6 / STEP_TOKENS), decay_start]` when `total_tokens == 100e6`.
  - `check_scaler(skipped: int, steps: int, loss: float, consecutive: int = 0) -> None`, called at every step. It raises `RuntimeError` if `loss` is not finite, if `consecutive ≥ 10`, or if `skipped > max(5, 0.01 × steps)`. Every metrics row has the GradScaler's scale.
  - CLI `python -m bda.proxy.train` with flags:
    - `--mix --shards --eval-shards --seed --tokens --device {mps,cuda,cpu} --precision {auto,bf16,fp16,fp32} --out --save-every 500 --resume --branch-from <ckpt> --decay-start <step> --stop-after <step>`;
    - `--n-layer --d-model --n-head --ffn-hidden` (test sizes only).
  - Precision `auto`: cuda gives fp16 if `not torch.cuda.is_bf16_supported(including_emulation=False)` (T4; the default counts emulated bf16), else bf16; mps gives bf16; cpu gives fp32. fp16 uses `torch.amp.GradScaler("cuda")`, unscaling before clipping; an overflowed step moves neither optimizer. fp16 on a non-cuda device exits with a message.
  - Checkpoint `ckpt_<step>.pt`, written through tmp and rename, holds: model and both optimizer states, scaler state, RNG state, global step, schedule, the sampler state (`batch.state`) of the last batch trained on (not of the prefetching sampler), mix sha256, shard-set sha256, per-pack shard hashes and tokenizer sha256, the skip counts, `torch.__version__` and the code hashes. A resume with another torch or other code warns and records it in the manifest. The newest two are kept, plus the branch points at 70M tokens and at `decay_start`. For B0 a checkpoint is about 0.47 GB, so a 100M run folder is about 2.1 GB with the final model (about 2.6 GB at its peak, during a save) [estimate].
  - `--resume` rebuilds the sampler with the same seed and calls `load_state_dict` (replay, no pickled sampler), and truncates `metrics.jsonl` and `composition.jsonl` to the checkpoint's step.
  - Branch loads model, optimizers and scaler from `--branch-from`, builds the sampler for the new `--mix` with `start_cursors` = the checkpoint's `pack_cursors`, and uses the schedule `(warmup 0, decay_start = --decay-start, total = checkpoint step + new tokens // STEP_TOKENS)`. Shared packs must have the parent's shard hashes. The tokens the parent had drawn but not trained on are dropped and recorded in the manifest; there is no fixed limit (real B0, seed 1234: 11,956 at step 4,272, 6,493 at step 5,188, at most 146,370 at any step). Every paired arm, the "continue B0" control too, goes through this path; a branched run's arm is `<mix>@<branch step>`.
  - Outputs (outside the repo, or under its git-ignored `data/runs/`; D6's guard): `metrics.jsonl`, `composition.jsonl`, `model.pt`, `ckpt_<step>.pt`, `run_manifest.json`.
    - The manifest has D6's fields plus `platform` (`kaggle-t4` | `mac-mps` | `cpu`), `precision`, `scaler_skipped_steps` and `branch` (parent checkpoint sha256, or null).
    - `tokens_per_s_mean` excludes the first 20 steps.

**Values the tests pin** (100M tokens): 6,103 steps; warmup 305; decay start 5,188; checkpoints at steps 4,272 (70M) and 5,188 (85M, the end of the stable phase, which is E18's branch point); `lr_scale(5646) ≈ 0.4995`.

- [ ] **Step 1: Write the failing tests.** CPU, tiny model: vocab 300, 2 layers, d 64, 4 heads, ffn 128, rows 2, seq_len 64.
  - `test_schedule_for_100m`: the values above exactly.
  - `test_lr_scale_shape`: 1/305 at step 1, 1.0 at 305 and at 5,188, 0.0 at 6,103.
  - `test_optimizer_groups`: the embedding weight is in Muon; norms are in AdamW; every parameter is in exactly one group.
  - `test_resume_is_bit_for_bit` (Review Focus 1): 40 steps straight against `--stop-after 20` then `--resume`. Every tensor of `state_dict` is equal (`torch.equal`), and so are the 40 losses.
  - `test_branch_continues_pack_cursors`: branch at step 20 to another mix. The first documents drawn from the shared packs are those the parent's sampler would draw next, and the manifest names the parent checkpoint's sha256.
  - `test_scaler_skip_guard` (Review Focus 2): `check_scaler(5, 10, 3.0)` passes and `(6, 10, 3.0)` raises; `(10, 1000, 3.0)` passes and `(11, 1000, 3.0)` raises; `consecutive=10` raises; `(0, 10, float("nan"))` raises.
  - `test_train_refuses_tokenizer_mismatch` (Review Focus 3).
  - `test_refuses_out_inside_repo` / `test_fp16_needs_cuda`.
  - `test_first_loss_near_ln_vocab`: the first logged loss is within 0.3 of ln 300.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/proxy/test_train.py -q`. Expected: FAIL.
- [ ] **Step 3: Vendor and adapt** `train_proxy.py` into `train.py`.
- [ ] **Step 4: Run.** Expected: PASS. Run the full suite. Expected: PASS.
- [ ] **Step 5: Commit and open a PR** (Refs the M4 issue).

### Task 10: bpb evaluation per slice and paired-bootstrap analysis with the δ rule

**Files:**
- Create: `src/bda/proxy/eval_bpb.py` (from D6 `eval_proxy.py`) and `src/bda/proxy/analyze.py` (from D6 `analyze.py`), both vendored and adapted
- Test: `tests/proxy/test_eval_bpb.py`, `tests/proxy/test_analyze.py`

**Interfaces:**
- Consumes: Task 6's eval shards; `ProxyLM.token_nll` (fp32 head).
- Adapted:
  - **eval:** heldout_v1 and its asserted totals are replaced by our eval shards; bytes come from `n_bytes`.
  - **analyze:** D6's `load_runs`, `check_same_docs`, `bootstrap_sums`, `seed_stats` and `compare_level` stay; `design`, `fit_*`, `best_mix` and `predict_*` go (no log-weight fit); the verdict becomes the spec's δ rule.
- Produces:
  - `doc_windows(ids: np.ndarray, seq_len: int, bos_id: int) -> list[tuple[np.ndarray, np.ndarray]]`. The first window's input starts with BOS; a later window starts from the previous token; EOS is never scored.
  - `score_slices(model, eval_shards: list[ShardInfo], *, seq_len: int, bos_id: int, device: str, precision: str) -> pd.DataFrame`, columns `slice, doc_id, bits, bytes, tokens`. It writes `<run>/eval/docs.csv.gz` and `<run>/eval/slices.csv` (`slice, bpb, docs, tokens, bytes`; groups `indic_mean` (unweighted mean of the 12) and `pooled`).
  - `fix_delta(b0_runs: list[Run]) -> dict[str, float]`: per slice and group, `max(0.005, 2 * stdev(bpb over seeds, ddof=1))`. It needs ≥ 2 seeds and raises otherwise.
  - `compare(runs: list[Run], *, baseline: str = "B0", delta: dict[str, float], n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame`, columns `arm, slice, delta_mean, ci_low, ci_high, seeds, verdict`.
    - `delta_mean` is the arm's bpb minus B0's; negative is better.
    - The paired bootstrap resamples documents within a slice (the same documents for every arm), averaging over the shared seeds; the CI is the 2.5th–97.5th percentile.
    - `better` iff `ci_high < 0 and -delta_mean > δ`; `worse` iff `ci_low > 0 and delta_mean > δ`; else `no difference`.
  - CLI `python -m bda.proxy.analyze --runs-dir <dir> --baseline B0 --fix-delta --out experiments/B0/results/delta.json`. With `--delta <json>` it compares arms. **δ is written once, after B0's three seeds and before any arm is read.**

- [ ] **Step 1: Write the failing tests.**
  - `test_bpb_uniform_model`: a model with all-zero logits gives `bits = (n_tokens − 1) × log2(V)` per document (EOS not scored) and `bpb = bits / bytes` exactly, for V = 300.
  - `test_windows_context_and_no_eos`: a document of 2,500 text tokens plus EOS, with seq_len 1,024, gives 3 windows (1,024, 1,024 and 452 targets); window 2's first input is text token 1,023; total scored = 2,500, EOS not among them.
  - `test_fix_delta_floor_and_sd`: seeds [1.000, 1.001, 1.002] give 0.005 (floor); [1.00, 1.01, 1.02] give 0.02.
  - `test_bootstrap_flags_planted_difference`: arm bits = base bits − 0.02 × bytes on every document gives `better`.
  - `test_small_consistent_difference_is_no_difference`: −0.001 bpb with a tight CI and δ = 0.005 gives `no difference`.
  - `test_check_same_docs_refuses_mismatch`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Vendor and adapt.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and open a PR** (Refs the M4 issue).

### Task 11: Mac smoke run (10M tokens) and E0's real-step throughput at 64K

**Files:**
- Create: `experiments/B0/smoke_mac.sh`, `experiments/E0/results/mps_realstep_65536.json`, `experiments/E0/calibration.json`
- Modify: `experiments/B0/NOTES.md` (smoke section), `experiments/E0/NOTES.md` (real-step row)
- Test: `tests/proxy/test_smoke_criteria.py`

**Interfaces:**
- Consumes: Tasks 7–10.
- Produces:
  - `smoke_verdict(metrics: list[dict], slices_step0: dict, slices_final: dict, vocab: int) -> dict` (in `bda.proxy.analyze`), with keys `passed`, `checks`.
  - `experiments/E0/calibration.json` holds `{"mac_mps_64k": {"bench_tok_s": 8841, "realstep_tok_s": <measured>, "peak_mem_gb": ..., "torch": ...}, "kaggle_t4": null}`. Task 12's probe fills `kaggle_t4` after approval.

**Pass criteria** (frozen here, before the run):
1. The first-step loss is within 0.3 of ln 65,536 = 11.090.
2. The mean loss of steps 1–50 > that of steps 251–300 > that of steps 561–610.
3. Every slice's final bpb is finite and below its bpb at step 0 (an untrained model scored first).
4. A resume check: `--stop-after 300`, then `--resume`. The final loss is within 1e-3 of the uninterrupted run. That is reported for MPS; bit-for-bit is proven on CPU in Task 9.

The spec's cross-check, "reproduce D6's B0 seed-1234 bpb within seed noise", cannot be run with a different tokenizer and different data. These criteria replace it, pending the owner's decision; NOTES says so.

- [ ] **Step 1: Write the failing test** `test_smoke_verdict`: a synthetic falling curve passes; a flat curve fails check 2; a NaN slice fails check 3.
- [ ] **Step 2: Implement `smoke_verdict`.** Run. Expected: PASS.
- [ ] **Step 3: Run** `caffeinate -ims experiments/B0/smoke_mac.sh`.
  - It trains B0 with seed 1234, 10,000,000 tokens (610 steps), `--device mps --precision bf16`, scoring the eval slices at step 0 and at the end, and the resume pair (about 30 min each at ≈ 6k tok/s [estimate]).
  - Expected: `smoke: passed` with all four checks listed.
  - If it fails, stop and debug (superpowers:systematic-debugging) before Task 12.
- [ ] **Step 4: E0 real-step.**
  - Write the mean tok/s over steps 21–610 (with the loader and prefetch) and the peak memory to `mps_realstep_65536.json` and `calibration.json`.
  - Add the row to the E0 NOTES next to the bench's 8,841 and the estimated 6.1k. Tag it measured.
- [ ] **Step 5: Commit and open a PR** (Refs the M4 issue; comment on E0 #1 with the measured real-step rate).

### Task 12: Kaggle scripts, study checks and the batch request (prepared, not run)

**Files:**
- Create:
  - `src/bda/proxy/kaggle.py`, `src/bda/proxy/check_study.py`;
  - `experiments/E0/kaggle/{probe.py,kernel-metadata.json}`, `experiments/B0/kaggle/{b0_session.py,kernel-metadata.json,dataset-metadata.json}`;
  - `experiments/B0/BATCH_REQUEST.md`, `experiments/BUDGET.md`.
- Modify: `.github/workflows/ci.yml` (run `python -m bda.proxy.check_study experiments`)
- Test: `tests/proxy/test_kaggle.py`, `tests/proxy/test_check_study.py`

**Interfaces:**
- Consumes: Tasks 9–11.
- Produces:
  - `@dataclass(frozen=True) class Job: arm: str; mix: str; seed: int; tokens: int`.
  - `plan_session(jobs: list[Job], *, gpus: int = 2, tok_s: float, max_hours: float) -> list[list[Job]]`: jobs per GPU in launch order. It refuses a plan whose estimate `tokens / tok_s / 3600 + 0.1` per job is over `max_hours` on any GPU.
  - `run_session(jobs, *, input_root: Path, work: Path, tok_s: float, max_hours: float, dry_run: bool = False) -> dict`. One `bda.proxy.train` subprocess per GPU (`CUDA_VISIBLE_DEVICES`), then `score_slices`.
    - A job whose `run_manifest.json` exists is skipped.
    - A job with checkpoints and no manifest is resumed (`--resume`).
    - No new job starts once `elapsed + estimate > max_hours`.
    - It writes `work/session_report.json`.
  - `check_study(manifests: list[dict]) -> list[str]` (ruling R-M3-14). Across all runs of a study: errors on a mix of `platform`, `device_name`, `precision`, `torch` minor version, `tokenizer_sha256`, `eval_shard_set_sha256`, `step_tokens` (`STEP_TOKENS`), `model` or `total_tokens`. Within one arm: also `train_shard_set_sha256`, `weights_sha256`, `schedule`, `optim_config` and `grad_clip`; arms may differ in these. A train shard name read by two runs must have the same hash in `train_shard_manifests_sha256`. A missing key is an error. The CLI exits non-zero on any error (spec Verification).
- Kaggle scripts:
  - Both scripts `pip install` the repo at a **pinned commit** of `github.com/daharalabs/bharat-data-atlas`.
  - They check `torch.__version__` and `hasattr(torch.optim, "Muon")`; if the image's torch lacks Muon, they install `torch==2.16.0` and record it.
  - They read inputs from the private dataset `bda-b0-shards`: shards, eval slices, the proxy `tokenizer.json` (research use only), `pools.json`.
  - `kernel-metadata.json`: `kernel_type: script`, `is_private: true`, `enable_gpu: true`, `enable_internet: true`, with the T4 × 2 accelerator field named as the current `kaggle kernels init` schema names it (confirm, do not guess), and `dataset_sources`.

**The two batches** (`BATCH_REQUEST.md`; spec "Run budget"; estimates tagged):

| Batch | Runs | Estimated session-hours | Outputs |
|---|---|---|---|
| 0: dataset upload | `kaggle datasets create` for `bda-b0-shards` (private, about 0.3 GB) | – | dataset id |
| 1: E0 probe | `probe.py`: fp16 segment-mask self-test on both GPUs; `measure_throughput` (vocab 65,536, rows 16, seq 1,024, 60 steps) on cuda:0 and cuda:1 at once; 300 real B0 steps per GPU with the loader; eval timing on all 18 slices | ≤ 0.75 | `kaggle_t4.json` → `calibration.json["kaggle_t4"]` |
| 2: B0 × 3 | Session A: B0 seeds 1234 (GPU 0) and 1235 (GPU 1); session B: seed 1236. Each run is 100M tokens with checkpoints at steps 4,272 and 5,188, then eval | At 15–30k tok/s: 0.9–1.9 h + 0.1 h per run, so ≤ 2.0 h per session and **≤ 4.0 in all** [estimate]; worst case with `max_hours=2.5` per session: 5.0 | 3 run folders (≈ 2.1 GB each [estimate], ≈ 2.6 GB at the peak of a save: the 70M and decay-start checkpoints and two rolling ones, all with optimizer state, the final model, eval) saved as a dataset version for E11/E18 branching; then `analyze --fix-delta` on the Mac writes `delta.json` |

- Batch 2 starts only after batch 1's numbers are in. If T4 < 15k tok/s, apply the spec's cut order before any study. Under 20k, warn and propose cuts.
- Each batch is launched only after the owner's written yes. Before launch, log the hours in `experiments/BUDGET.md` (a weekly table: week, batch, session-hours estimated and actual, GPU; Modal spend 0).

- [ ] **Step 1: Write the failing tests.**
  - `test_plan_session_balances_and_refuses_over_budget`: 3 jobs on 2 GPUs give [[s1234, s1236], [s1235]] by default order; with `max_hours=1.0` at 15k tok/s, `ValueError`.
  - `test_driver_resumes_partial_and_skips_finished` (Review Focus 1): a fixture work dir with one finished run (manifest present) and one partial run (checkpoints only). The dry-run plan says `skip` and `resume --resume <dir>`.
  - `test_driver_cpu_end_to_end`: `run_session` with `--device cpu`, a tiny model, 2 × 32,768 tokens and fixture shards ends with two manifests and two `slices.csv`.
  - `test_check_study_flags_mixed_platform` / `test_check_study_passes_uniform`.
  - `test_kernel_metadata_is_private_and_pinned`: both `kernel-metadata.json` files have `is_private: true`, and both scripts carry a 40-hex commit.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS; CI green.
- [ ] **Step 5: Dry runs on the Mac**, recording the output in `BATCH_REQUEST.md`:
  - `python -m bda.proxy.kaggle --dry-run --input data/B0 --jobs B0:1234,B0:1235,B0:1236 --tok-s 15000 --max-hours 2.5`;
  - the same with `--tok-s 30000`.
  - Expected: two sessions planned, each under 2.5 h.
- [ ] **Step 6: Post B0's mix on the E6 issue (#7) as frozen**, before any run. Post the δ definition with it: per slice, `max(0.005, 2 × sample SD over B0's 3 seeds)`, fixed before any arm is read. Note that E6's arm pools come in the next plan.
- [ ] **Step 7: Commit and open a PR** (Refs the M4 issue). **Do not run `kaggle kernels push` or `kaggle datasets create`.**

### Task 13: Status: README, issues, the batch request to the owner

**Files:**
- Modify: `README.md` (status line and the results table rows for E4b, E5 and M4 setup); `experiments/B0/NOTES.md` (index)
- Test: none new. Verification: `.venv/bin/pytest -q -m "not net and not slow" && .venv/bin/ruff check .`, and every relative link in README resolves to a committed file.

**Interfaces:** consumes every earlier task's results files. Produces no code.

- [ ] **Step 1: README.**
  - Status line: "M0–M2 done (E4b decided), M3: E5 done, M4: pipeline ready on the Mac; first Kaggle batch awaiting approval."
  - Add the rows for E4b (vocabulary and proxy tokenizer), E5 (filter bias: headline retention gap, tagged) and the smoke run.
  - Every number in them is copied from a results file and tagged, under its setup line.
- [ ] **Step 2: Issues.**
  - Comment on the M4 setup issue with `BATCH_REQUEST.md`'s table and the explicit question "approve batch 0+1 (≤ 0.75 session-h)?". Batch 2 is asked separately after batch 1.
  - Update the project board (#26 and #6 done, M4 setup in review).
- [ ] **Step 3: Independent number check.** A Sonnet-high review subagent rechecks every number added to README and NOTES against the results files. Fix any finding before merge.
- [ ] **Step 4: Commit and open a PR** (Closes the M4 setup issue). Batch 1 itself gets its own issue when the owner approves it.

---

**Next plan (after batch 1 and 2 land):** E6 arm pools and batches, E13/E14 arms, E11 branching from the 70M checkpoints, E15 classifier (M3 continued), E16 extraction audit.

# M0–M2: Foundations, Source Atlas, Tokenizer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the `bharat-data-atlas` repo as a working research project and produce three results:
1. E0: throughput calibration.
2. E1: the source atlas with measured audit cards.
3. E2–E4: fertility tables, domain fertility, the vocab sweep and the vocab decision.

**Architecture:**
- One Python package `bda` (src layout) with small single-purpose modules: `atlas/`, `fetch/`, `audit/`, `tokenizer/`, `proxy/`, `figures/`.
- Each experiment lives in `experiments/E<n>/`: a `run.sh` that calls `python -m bda.<module>` entry points and writes `results/*.json|csv` plus a `NOTES.md` whose tables start with a setup line.
- Data samples live in `data/` (git-ignored); only manifests (sha256, counts, source revision) are committed.

**Tech Stack:** Python 3.12 (uv venv), PyTorch 2.x (MPS/CUDA), Hugging Face `tokenizers` + `huggingface_hub` + `datasets` (streaming), `tiktoken`, `regex`, `pygments`, `pyarrow`, `datasketch`, `pyyaml`, `matplotlib`, `pytest`, `ruff`; GitHub CLI `gh`; Kaggle CLI.

**Spec:** `docs/specs/2026-12-22-bharat-data-atlas-design.md`. Research inputs: `docs/research/2026-12-22-*.md`.

## Global Constraints

- **$0 real money.** Mac first, then Kaggle's free T4, then free Modal credit only. No paid compute without Sourav's explicit yes.
- **Public repo from day one.**
  - Never commit lab data, tokens or keys, and never commit private paths (`/Users/...`, `.local`).
  - Commits use the repo-local identity `Sourav Dhar <77230460+sourav-dhar@users.noreply.github.com>`.
  - **No AI attribution** in commits, PRs or issues.
- **Course material.** It is the primary reference, cited where used. Never commit verbatim lesson text, the full transcript or widget HTML. Short quotes with credit are fine.
- **Classmates' code is re-implemented and cited, never pasted.**
  - Only Sourav's own lab code may be vendored, with a credit header: `# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/<file> (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).`
- **Licences.**
  - Code is Apache-2.0.
  - A data sample is committed only if its licence is CC0, CC-BY or ODC-By and it is under 1 MB. Otherwise commit the manifest only.
- **Numbers.** Every number in a committed table carries one tag: `measured`, `published` (with link) or `estimate`. Every results table starts with a setup line: what, data, tokenizer revision, hardware, date.
- **Long Mac jobs** run under `caffeinate -ims`.
- **Language set** (FLORES-200 codes). Top Indian languages by speakers plus Punjabi and Assamese:
  - `hin_Deva ben_Beng mar_Deva tel_Telu tam_Taml guj_Gujr urd_Arab kan_Knda ory_Orya mal_Mlym pan_Guru asm_Beng`
  - plus `eng_Latn`.
  - Short codes: `hi bn mr te ta gu ur kn or ml pa as en`.
- **Fertility.** Tokens (no special tokens, no BOS) divided by units, summed over the corpus: `sum(tokens)/sum(units)`, never a mean of ratios. The FLORES split is **dev+devtest**, to match the lab reference.

## Review Focus

1. **Indic text with ZWJ/ZWNJ, nukta or virama, and NFD input.**
   - Unit counters must count the same text the same way after NFC.
   - Test: `test_units_nfc_invariant` in Task 6, which asserts `count_units(nfd(x)) == count_units(nfc(x))` for words and faithful units on a Bengali string containing a nukta.
2. **Empty or whitespace-only documents, and documents with no units.**
   - Fertility must skip them, not divide by zero.
   - Test: `test_fertility_skips_zero_unit_docs` in Task 6.
3. **HF tokenizers that add BOS/EOS by default** (Gemma, Llama).
   - Counts must exclude special tokens, or Gemma rows drift from the lab reference.
   - Test: `test_hf_counts_exclude_specials` in Task 7. Encoding `"a"` with Gemma-style post-processing returns the same count as `add_special_tokens=False`.
4. **Gated or missing HF repos, rate limits and network drops** during sampling.
   - The sampler must fail with the repo id in the message and leave no half-written parquet.
   - Test: `test_sampler_atomic_write` in Task 5. It writes to a temp file and renames, and a simulated exception leaves no output file.
5. **BPE truncation at a size where special tokens sit at the end of the id range.**
   - Truncation must keep all special tokens and stay lossless.
   - Test: `test_truncate_keeps_specials_and_roundtrips` in Task 10.

---

### Task 1: Repo scaffold, environment, CI

**Files:**
- Create:
  - `pyproject.toml`, `src/bda/__init__.py`, `.gitignore`, `LICENSE` (Apache-2.0 text);
  - `README.md` (one-paragraph stub; the editorial version comes in M7);
  - `CREDITS.md`, `DATA_LICENSES.md`, `CITATION.cff`;
  - `.github/workflows/ci.yml`, `.github/ISSUE_TEMPLATE/experiment.yml`, `.github/ISSUE_TEMPLATE/source.yml`, `.github/pull_request_template.md`.
- Test: `tests/test_smoke.py`

**Interfaces:** Produces the package `bda` with `bda.__version__ = "0.1.0"`. Optional dependency groups: `[project.optional-dependencies] dev = [pytest, ruff]`, `mac = [mlx-lm]`.

- [ ] **Step 1: Write the failing test.** `tests/test_smoke.py::test_version` asserts `bda.__version__ == "0.1.0"`.
- [ ] **Step 2: Run** `uv venv --python 3.12 .venv && uv pip install -e '.[dev]' && .venv/bin/pytest -q`. Expected: FAIL with ImportError (no package yet).
- [ ] **Step 3: Write `pyproject.toml`.**
  - Hatchling, src layout.
  - Dependencies: `torch, tokenizers, huggingface_hub, datasets, tiktoken, regex, pygments, pyarrow, datasketch, pyyaml, matplotlib, numpy, pandas`.
  - Ruff: line length 120.
  - Write `src/bda/__init__.py`.
  - `.gitignore`: `.venv/ data/ runs/ *.pt __pycache__/ .DS_Store .env`.
- [ ] **Step 4: Fill the stub files.**
  - **CREDITS.md:**
    - "Origins": began as a design brief in the ERA V5 course (The School of AI, Session 3, 2026).
    - The D6 proxy code (Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
    - The lab's tokenizer harness (Team 3: Soham Niyogi, Riya Agrahari and others) and its decontamination rule (Team 9), cited, not copied.
    - BrahmicTokenizer-131K (Apache-2.0).
  - **CITATION.cff:** author Sourav Dhar.
  - **CI:** ubuntu, Python 3.12, `pip install -e .[dev]`, `ruff check .`, `pytest -q -m "not net and not slow"`.
  - **Issue templates:**
    - *experiment:* Hypothesis, Method, Decision rule (frozen before running), Compute & cost, Outputs.
    - *source:* id, URL, licence, gated, human/synthetic, stages, status, reason.
  - **PR template:** Closes #, What changed, Results (tagged numbers), How verified, Checklist (no private paths, no lab data, no AI attribution).
- [ ] **Step 5: Register pytest markers** `net` and `slow` in `pyproject.toml`. Run `.venv/bin/pytest -q && .venv/bin/ruff check .`. Expected: 1 passed, ruff clean.
- [ ] **Step 6: Commit.** `git add -A -- . ':!data' && git commit -m "chore: scaffold package, CI, templates, licences"`

### Task 2: Source registry and registry-only cards

**Files:**
- Create: `src/bda/atlas/__init__.py`, `src/bda/atlas/registry.py`, `src/bda/atlas/cards.py`, `atlas/sources.yaml`, `atlas/cards/` (generated)
- Test: `tests/atlas/test_registry.py`, `tests/atlas/test_cards.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Source` with fields:
    - `id: str`, `name: str`, `url: str`, `hf_id: str | None`, `licence: str` (SPDX id or `LicenseRef-<slug>`);
    - `gated: Literal["no","auto","manual"]`, `origin: Literal["human","synthetic","mixed","ocr","translated"]`;
    - `stages: tuple[str, ...]` (subset of `PT MID SFT PREF RL EVAL`);
    - `status: Literal["green","amber","red","hold"]`, `reason: str`;
    - `course_ref: str | None` (e.g. `"transcript L446; widget 11"`), `languages: tuple[str, ...]`, `sample: dict | None` (how to sample: `config`, `split`, `text_field`, `lang_field`).
  - `load_registry(path: Path) -> list[Source]`
  - `validate(sources) -> list[str]` (error strings)
  - `render_card(source: Source, audit: dict | None) -> str`
  - `write_cards(sources, audits: dict[str, dict], out_dir: Path) -> None`

- [ ] **Step 1: Write the failing tests.**
  - `test_load_registry_roundtrip`: a 2-entry yaml fixture loads to two `Source` objects with tuple fields.
  - `test_validate_rejects_bad_status`: `status: "maybe"` gives one error naming the id.
  - `test_validate_red_has_no_training_stage`: `status: red` with `stages: [PT]` gives an error.
  - `test_validate_unique_ids`.
  - `test_card_has_licence_and_status_table`: the card contains `| Licence |` and the SPDX id.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/atlas -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `registry.py` and `cards.py`** with the signatures above. Cards are Markdown with:
  - a header table (licence, gated, origin, stages, status, course reference);
  - a "Why" paragraph (`reason`);
  - an "Audit" section that is `_not yet measured_` when `audit is None`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Populate `atlas/sources.yaml`** from `docs/research/2026-12-22-india-source-survey.md`, Tables 1–8.
  - Include **every** row: course-named and added, about 60 entries, including red and hold ones with their reason.
  - Status mapping:
    - green: clear permissive licence;
    - amber: share-alike, attribution with obligations, or "training-only terms";
    - red: unknown, NC or all-rights-reserved used for training;
    - hold: rights unverified.
  - Evaluation-only sets get `stages: [EVAL]`.
  - Add `python -m bda.atlas.cards --registry atlas/sources.yaml --out atlas/cards` (an argparse `main`) and run it.
- [ ] **Step 6: Run** `.venv/bin/python -m bda.atlas.registry --check atlas/sources.yaml`. Expected: `OK <n> sources, 0 errors`.
- [ ] **Step 7: Commit.** `git commit -m "feat(atlas): source registry with ~60 entries and generated cards"` (stage `src/bda/atlas`, `tests/atlas`, `atlas/`).

### Task 3: GitHub project bootstrap

**Files:** none new.

**Interfaces:** Produces:
- public repo `sourav-dhar/bharat-data-atlas`, with `main` pushed;
- labels, milestones M0–M7, issues E0–E10 plus infrastructure issues, and a project board "Bharat Data Atlas".

- [ ] **Step 1: Check the identity and the files.**
  - `git log --format=%ae | sort -u` prints only the noreply address.
  - `git grep -nE '/Users/|\.local/|gmail'` and the private-pattern list kept outside the repo print nothing.
- [ ] **Step 2: Create and push.** `gh repo create sourav-dhar/bharat-data-atlas --public --source . --push --description "A measured data recipe for an India-first 40B model"`, then set topics with `gh repo edit --add-topic llm,data,india,tokenizer,indic,research`.
- [ ] **Step 3: Labels.** `gh label create` for:
  - `experiment, source, tokenizer, eval, infra, docs, compute:mac, compute:kaggle, compute:modal, finding`;
  - distinct muted colours.
- [ ] **Step 4: Milestones.** `gh api repos/:owner/:repo/milestones -f title=...` for M0 Setup · M1 Atlas · M2 Tokenizer · M3 Cleaning · M4 Ablations · M5 Evaluation & Alignment · M6 Recipe & Report · M7 Presentation.
- [ ] **Step 5: Issues.**
  - One issue per experiment E0–E10 from the spec table, using the experiment template: hypothesis, method, decision rule, compute, outputs.
  - Infrastructure issues: Scaffold & CI (#M0), Source registry (#M1), README & Pages (#M7).
  - Each issue gets a milestone and labels.
- [ ] **Step 6: Project board.** `gh project create --owner sourav-dhar --title "Bharat Data Atlas"`, then add all issues.
- [ ] **Step 7: Branch protection on `main`.** Require a PR, with no required approvals (solo repo) and status check `ci`. Verify with `gh api repos/sourav-dhar/bharat-data-atlas/branches/main/protection`, which prints JSON.

From here on every task lands as **one branch and one PR** ("Closes #n"). The independent review subagent posts its findings as PR review comments. Sourav merges.

### Task 4: Vendor the proxy model; E0 throughput on MPS

**Files:**
- Create: `src/bda/proxy/__init__.py`, `src/bda/proxy/model.py` (vendored), `src/bda/proxy/bench.py`, `experiments/E0/run_mac.sh`, `experiments/E0/NOTES.md`
- Test: `tests/proxy/test_model.py`, `tests/proxy/test_bench.py`

**Interfaces:**
- Consumes: the lab file `teams/01-data-a/mix/proxy/model.py` at upstream main `ef53ff1e`. It is pure PyTorch, with `ModelConfig`, `ProxyLM.loss_sum(x, y, seg=None, chunk=4096) -> (Tensor, int)`, `ProxyLM.token_nll`, `ProxyLM.n_params()` and `autocast_ctx(device, mode)`.
- Produces: `measure_throughput(cfg: ModelConfig, device: str, rows: int = 16, seq_len: int = 1024, steps: int = 30, warmup: int = 5, autocast: str = "auto") -> dict`, which returns keys `tok_per_s`, `peak_mem_bytes`, `params`, `device`, `vocab`, `torch`.

- [ ] **Step 1: Vendor `model.py`** byte-for-byte below the credit header from Global Constraints. Add the vendored tests `test_param_count_of_the_proxy` (92.0M ± 0.3M at vocab 131,072), `test_initial_loss_is_ln_vocab_not_486` and `test_no_attention_across_segments`, with imports changed to `from bda.proxy.model import ...`.
- [ ] **Step 2: Write `test_bench_returns_positive_rate_on_cpu`.** It runs `measure_throughput(ModelConfig(vocab_size=300, n_layer=2, d_model=64, n_head=4, ffn_hidden=128), "cpu", rows=2, seq_len=64, steps=3, warmup=1)` and asserts `tok_per_s > 0` and `params["total"] > 0`.
- [ ] **Step 3: Run** `.venv/bin/pytest tests/proxy -q`. Expected: the bench test fails, the model tests pass.
- [ ] **Step 4: Implement `measure_throughput`.**
  - Use AdamW with lr 1e-3 and random token batches.
  - Sync the device around the timed loop.
  - `tok_per_s = rows*seq_len*steps/elapsed`.
  - On MPS, read peak memory from `torch.mps.driver_allocated_memory()`.
  - Add a `__main__` with `--vocab --device --rows --seq-len --steps --out` that writes JSON.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: E0 on the Mac.**
  - `experiments/E0/run_mac.sh` runs `caffeinate -ims .venv/bin/python -m bda.proxy.bench --device mps --vocab {65536,131072} --steps 60 --out experiments/E0/results/mps_<vocab>.json`.
  - Run it, then record both rates in `NOTES.md` with the setup line, tagged measured.
  - Expected: about 4–6k tok/s at 131,072, as in the lab's measured 4,244 on this Mac; faster at 65,536.
- [ ] **Step 7: Commit, then PR "E0: MPS calibration" (Closes the E0 issue partially).**

### Task 5: Streaming sampler with provenance manifests

**Files:**
- Create: `src/bda/fetch/__init__.py`, `src/bda/fetch/sample.py`
- Test: `tests/fetch/test_sample.py` (local fixtures; one `@pytest.mark.net` test)

**Interfaces:**
- Consumes: `Source` (Task 2) with `sample = {config, split, text_field, lang_field?, data_files?}`.
- Produces:
  - `sample_source(src: Source, out_dir: Path, *, lang: str | None = None, max_chars: int = 200_000_000, seed: int = 1234, max_docs: int | None = None) -> Path`. It writes `out_dir/<src.id>[.<lang>].parquet` with columns `doc_id, text, source_id, lang` and a sibling `.manifest.json` with `source_id, hf_id, revision (commit sha), files, rows, chars, sha256, seed, created_utc`.
  - `read_sample(path: Path) -> pyarrow.Table`.

- [ ] **Step 1: Write the failing tests.**
  - `test_sample_local_parquet_deterministic`: two calls on a fixture parquet (via `data_files` pointing to a local file) give the same sha256.
  - `test_sample_respects_max_chars`.
  - `test_doc_id_stable`: `doc_id = sha256(source_id + "\x00" + text)[:16]`.
  - `test_sampler_atomic_write` (Review Focus 4).
  - `@net test_sample_hf_smoke`: 50 docs from `HuggingFaceFW/fineweb-2` config `ben_Beng`; asserts rows == 50 and the manifest has a 40-hex revision.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Resolve the revision with `huggingface_hub.HfApi().dataset_info(hf_id).sha`.
  - Stream with `datasets.load_dataset(hf_id, config, split=split, streaming=True, revision=rev)` and `.shuffle(seed, buffer_size=10_000)`; with `data_files`, use the parquet builder.
  - Apply NFC to text and drop empty texts.
  - Stop at `max_chars` or `max_docs`.
  - Write to `*.tmp` and then `os.replace`.
- [ ] **Step 4: Run** `pytest tests/fetch -q -m "not net"`, then `pytest tests/fetch -q -m net`. Expected: PASS, with the network test needing internet.
- [ ] **Step 5: Commit and PR.**

### Task 6: Fertility units and the fertility function

**Files:**
- Create: `src/bda/tokenizer/__init__.py`, `src/bda/tokenizer/units.py`, `src/bda/tokenizer/fertility.py`
- Test: `tests/tokenizer/test_units.py`, `tests/tokenizer/test_fertility.py`

**Interfaces:**
- Produces:
  - `UNIT_KINDS = ("word", "faithful", "code", "latex", "json")`
  - `count_units(text: str, kind: str, *, lexer: str | None = None) -> int`
  - `@dataclass class Counter: name: str; encode_len: Callable[[str], int]`
  - `fertility(counter: Counter, texts: Iterable[str], kind: str, *, lexer: str | None = None) -> dict` with keys `tokens`, `units`, `docs`, `fertility`, `chars`, `tokens_per_char`.

**Unit definitions** (exact; all on NFC text):
- `word`: `len(text.split())`.
- `faithful`: matches of `regex` `[\p{L}\p{M}\p{N}]+|[^\s\p{L}\p{M}\p{N}]`.
- `code`: pygments tokens from `get_lexer_by_name(lexer)` whose value is not whitespace-only.
- `latex`: matches of `\\[A-Za-z]+|\\.|[A-Za-z]+|\d+(?:\.\d+)?|[^\sA-Za-z\d]`.
- `json`: pygments `JsonLexer` tokens whose value is not whitespace-only.

- [ ] **Step 1: Write the failing tests** with hand counts:
  - `count_units("नमस्ते, दुनिया!", "faithful") == 4`;
  - `count_units("The model learns.", "word") == 3`;
  - `count_units("def f(x):\n    return x+1", "code", lexer="python") == 10` (def f ( x ) : return x + 1);
  - `count_units(r"\frac{a}{b}+12.5=x_1", "latex") == 13`;
  - `count_units('{"name": "get_weather", "arguments": {"city": "Pune"}}', "json") == 13` (`{ "name" : "get_weather" , "arguments" : { "city" : "Pune" } }`, with each key, value and punctuation mark counted once);
  - `test_units_nfc_invariant` (Review Focus 1);
  - `test_fertility_sums_not_means`: two docs with (tokens, words) (2,1) and (10,10) give 12/11, not 1.5;
  - `test_fertility_skips_zero_unit_docs` (Review Focus 2).
- [ ] **Step 2: Run** `pytest tests/tokenizer -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `units.py` and `fertility.py` as specified. Adjust a hand count only if pygments' real tokenisation differs, and record the difference in the test docstring.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and PR.**

### Task 7: E2: tokenizer registry, FLORES loader, reproduce the lab rows, full table

**Files:**
- Create: `src/bda/tokenizer/registry.py`, `src/bda/tokenizer/flores.py`, `experiments/E2/run.sh`, `experiments/E2/reference.json`, `experiments/E2/NOTES.md`, `src/bda/figures/fertility_parity.py`
- Test: `tests/tokenizer/test_registry.py`

**Interfaces:**
- Consumes: `Counter`, `fertility` (Task 6).
- Produces:
  - `TOKENIZERS: dict[str, dict]`, mapping name to `{kind: "hf"|"tiktoken"|"file", repo|encoding|path, revision}`. Entries:
    - `gemma-4` (`google/gemma-4-31B-it`)
    - `sarvam-30b` (`sarvamai/sarvam-30b`)
    - `qwen3.8` (`Qwen/Qwen3.8-27B`)
    - `llama-4` (`unsloth/Llama-4-Scout-17B-16E-Instruct`)
    - `deepseek-v4` (`deepseek-ai/DeepSeek-V4-Flash-Base`)
    - `krutrim-2` (`krutrim-ai-labs/Krutrim-2-instruct`)
    - `brahmic-131k` (`theschoolofai/BrahmicTokenizer-131K`)
    - `o200k` (tiktoken)
  - `load_counter(name: str) -> Counter`, which downloads only tokenizer files, encodes with no special tokens and records the resolved revision.
  - `load_flores(root: Path, langs: list[str]) -> dict[str, list[str]]` (dev+devtest).

- [ ] **Step 1: Write the failing tests.**
  - `test_hf_counts_exclude_specials` (Review Focus 3): a local tokenizer.json fixture with a BOS post-processor; `load_counter` on a `file` entry counts `"a"` as 1.
  - `test_registry_entries_have_revision_field`.
- [ ] **Step 2: Implement.**
  - FLORES comes from `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`, downloaded to `data/flores200/` and verified by sha256 (record it). It is CC-BY-SA-4.0; don't commit the text.
- [ ] **Step 3: Reference check.**
  - Write `experiments/E2/reference.json` with these lab values (published in the lab's `teams/03-tokenizer/COMPARE.md`, 27 Oct 2026; FLORES-200 dev+devtest, tokens per whitespace word):
    - `brahmic-131k`: en 1.2352, hi 1.6429, bn 2.3295, ta 3.1166, te 3.0292, kn 3.2734, ml 3.4738, mr 2.5723, gu 2.2748, pa 2.5955, or 4.1287, as 2.7535
    - `o200k`: en 1.2229, hi 1.6432, bn 2.3330, ta 3.1496, te 3.0486, kn 3.3039, ml 3.4955, mr 2.5741, gu 2.2901, pa 2.7187, or 6.7948, as 2.7624
    - `gemma-4`: en 1.2366, hi 1.3857, bn 1.6764, ta 2.3649, te 2.8299, kn 3.2606, ml 3.3266, mr 1.9986, gu 2.4006, pa 2.8237, or 4.8339, as 2.8158
    - `sarvam-30b`: en 1.2368, hi 1.3857, bn 1.6765, ta 2.3649, te 2.3186, kn 2.5618, ml 2.9350, mr 1.9986, gu 1.9340, pa 1.6313, or 1.9659, as 2.8159
  - `experiments/E2/run.sh` runs `python -m bda.tokenizer.e2 --check-reference`. That fails with a non-zero exit if any |ours − ref| > 5e-5.
- [ ] **Step 4: Run E2 on the Mac.**
  - All 8 tokenizers × 13 languages (Urdu included).
  - Also report tokens per FLORES sentence relative to English (**parity**; the sentences are parallel).
  - Write `results/fertility.csv` and `results/parity.csv`.
  - Expected: the reference check passes, then the full table is written.
- [ ] **Step 5: Figure.** `python -m bda.figures.fertility_parity` writes `figures/e2_parity_{light,dark}.svg`: horizontal bars per language, one series per tokenizer, with a 1.25× parity line. Use the palette and fonts of the future design system (a neutral placeholder until M7) and data from `results/parity.csv` only.
- [ ] **Step 6: NOTES.md** gets the setup line, both tables and three plain-language findings. Commit and open a PR (Closes E2).

### Task 8: E3: domain fertility (code, math, science, agentic)

**Files:**
- Create: `experiments/E3/sources.yaml`, `experiments/E3/run.sh`, `experiments/E3/NOTES.md`, `src/bda/tokenizer/e3.py`
- Test: `tests/tokenizer/test_e3.py`

**Interfaces:** Consumes `sample_source` (Task 5), `fertility` and `count_units` (Task 6), and `load_counter` (Task 7).

- [ ] **Step 1: Write the failing test.** `test_e3_rows_shape`: on 3 tiny in-memory docs per domain, `run_domain(counter, docs, kind, lexer)` returns one row with `fertility > 0` and `tokens_per_char > 0`.
- [ ] **Step 2: Implement `run_domain` and `main`.**
  - `main` reads `experiments/E3/sources.yaml`. Each domain lists its HF id, config, split, field, unit kind, lexer and doc count. Pin the choices:
    - **code:** a permissively licensed code dataset with ≥ 500 files for each of python, javascript, typescript, java, go, rust, cpp and sql. Record the repo id and revision. If The Stack variants are gated and not accepted, use `codeparrot/github-code-clean` filtered to permissive licences.
    - **math:** `HuggingFaceTB/finemath` (`finemath-4plus`), 2,000 docs, `latex`.
    - **science:** `allenai/peS2o`, 2,000 docs, `word`.
    - **agentic:** `Salesforce/xlam-function-calling-60k`, 2,000 rows. `query` is scored as `word` and the concatenated `tools` + `answers` JSON as `json`.
  - Plus HumanEval, MBPP and GSM8K tokens/char, for comparison with the lab's code/math suite (measurement only; nothing trains on them).
- [ ] **Step 3: Run** for all E2 tokenizers. Write `results/domain_fertility.csv` and an `e3_domain_{light,dark}.svg` grouped-bar figure.
- [ ] **Step 4: NOTES.** Write up which unit makes "fertility for code, math and agentic work" meaningful and why (the instructor's question), with tagged numbers. Commit and open a PR (Closes E3).

### Task 9: Tokenizer training corpus

**Files:**
- Create: `experiments/E4/corpus.yaml`, `src/bda/tokenizer/corpus.py`
- Test: `tests/tokenizer/test_corpus.py`

**Interfaces:**
- Consumes: `sample_source` (Task 5).
- Produces: `build_corpus(spec: dict, out: Path, *, alpha: float, total_chars: int, seed: int = 1234) -> Path`. It writes one text file per language (`out/<lang>.txt`, one document per line, newlines inside a document escaped as U+2028) plus `corpus_manifest.json` with per-language chars, shares and source revisions.

**Rules:**
- Languages: the 12 Indic + English + code + math.
- Indic text comes from `HuggingFaceFW/fineweb-2`, a source that is **not** FLORES. English from `fineweb-edu`. Code and math from the E3 sources, but different documents (offset by seed).
- Share by temperature sampling: `share_l ∝ size_l^alpha`, where `size_l` is the available char count measured from the sample manifests.
- Total 3 GB of chars by default.

- [ ] **Step 1: Write the failing tests.**
  - `test_alpha_zero_gives_uniform_shares`.
  - `test_alpha_one_gives_proportional_shares`.
  - `test_no_flores_sentence_in_corpus`: plant one FLORES sentence in a fixture source; it is filtered by an exact-line check against `load_flores`.
- [ ] **Step 2: Implement.** Expected: PASS.
- [ ] **Step 3: Build corpora** for `alpha ∈ {0.3, 0.5, 0.7}` on the Mac and commit only the manifests.
- [ ] **Step 4: Commit and open a PR.**

### Task 10: BPE trainer and truncation sweep

**Files:**
- Create: `src/bda/tokenizer/train_bpe.py`, `src/bda/tokenizer/truncate.py`
- Test: `tests/tokenizer/test_train_bpe.py`, `tests/tokenizer/test_truncate.py`

**Interfaces:**
- `train_bpe(corpus_dir: Path, vocab_size: int, out: Path, *, specials: list[str], min_frequency: int = 2) -> Path` writes `tokenizer.json`.
  - HF `tokenizers` ByteLevel BPE.
  - Normaliser NFC.
  - Pre-tokeniser: the GPT-4-style split regex plus **single-digit splitting** (`\p{N}` one at a time) plus a **script-boundary split**, so no token crosses scripts.
  - Specials are placed **after** all merges.
- `truncate(tokenizer_json: Path, vocab_size: int, out: Path) -> Path` keeps the 256 byte tokens, the first `vocab_size - 256 - len(specials)` merges in rank order and every special token (re-indexed after the merges).
- `SPECIALS`: 256 reserved strings, as `<|endoftext|> <|im_start|> <|im_end|> <|tool_call|> <|/tool_call|> <|tool_result|> <|/tool_result|> <|think|> <|/think|> <|pad|>` + `<|lang_xx|>` for 13 languages + `<|reserved_i|>` to fill 256.

- [ ] **Step 1: Write the failing tests** on a 2 MB mixed fixture corpus:
  - `test_truncation_equals_direct_training`: train at 4,096 and truncate to 2,048. The merges equal a direct 2,048 training (both minus specials), with an identical encoding on 200 held-out lines.
  - `test_truncate_keeps_specials_and_roundtrips` (Review Focus 5): `decode(encode(x)) == nfc(x)` on Bengali + code + emoji lines.
  - `test_no_cross_script_tokens`: no vocab entry decodes to characters from two different scripts.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** If the prefix property fails because of tie-breaking, record it in the test and switch the sweep to direct trainings at each size, which takes longer and needs no other change.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and open a PR.**

### Task 11: E4: vocab sweep and the vocab decision

**Files:**
- Create: `src/bda/tokenizer/e4.py`, `experiments/E4/run.sh`, `experiments/E4/NOTES.md`, `src/bda/figures/vocab_knee.py`
- Test: `tests/tokenizer/test_e4.py`

**Interfaces:**
- Consumes: Tasks 6, 7, 9 and 10.
- Produces:
  - `decide_vocab(rows: pd.DataFrame, *, parity_max: float = 1.25, gain_min: float = 0.01, undertrained_max: float = 0.05, code_slack: float = 0.02) -> dict` with keys `vocab`, `alpha`, `reasons`.
  - `undertrained_share(tokenizer, sample_texts, budget_tokens: float = 10e12, min_count: float = 1e5) -> float`, the share of non-special ids whose `freq_in_sample × budget_tokens < min_count`.
  - `embedding_share(vocab, d_model=6144, n_params=40e9, tied=False) -> float`, computed as `2·V·d/N` when untied.

**Decision rule** (also frozen in the E4 issue before running). Pick the smallest V in `{65536, 98304, 131072, 163840, 196608, 229376, 262144, 327680}` such that:
- every focus language has parity ≤ 1.25, or growing to the next V improves mean Indic fertility by < 1%;
- `undertrained_share` ≤ 5%;
- code and math tokens per unit are within 2% of o200k's.

Ties go to the smaller V. Pick α by the best mean Indic parity at the chosen V.

- [ ] **Step 1: Write the failing tests.**
  - `test_decide_vocab_picks_smallest_passing` (synthetic table).
  - `test_embedding_share_40b`: `embedding_share(262144, 6144, 40e9) ≈ 0.0805`.
  - `test_undertrained_share_toy`.
- [ ] **Step 2: Implement.** Expected: PASS.
- [ ] **Step 3: Sweep.**
  - For each α, train at 327,680 once (Mac, under caffeinate) and truncate to every V.
  - At each V and α, measure FLORES fertility and parity, the domain units from E3, `undertrained_share` and `embedding_share`.
  - Write `results/sweep.csv`.
- [ ] **Step 4: Decide.** Run `decide_vocab`, which writes `results/decision.json`. Draw `e4_knee_{light,dark}.svg`: mean Indic fertility vs V per α, with Gemma 4, Sarvam-30B and o200k as reference points and the chosen V marked.
- [ ] **Step 5: NOTES.**
  - The answer to the assignment's fertility questions: a fertility target per language, per domain and per unit, and the vocab size, each traced to the rule.
  - The comparison with Gemma 4's 262K.
  - The 64K proxy tokenizer: a truncation of the chosen tokenizer, for M4.
- [ ] **Step 6: Commit and open a PR** (Closes E4 and the M2 milestone).

### Task 12: E1: audits and measured cards

**Files:**
- Create: `src/bda/audit/{__init__,script,dup,pii,contam,translationese}.py`, `src/bda/audit/run.py`, `experiments/E1/run.sh`, `experiments/E1/NOTES.md`, `src/bda/figures/atlas_map.py`
- Test: `tests/audit/test_*.py` (one per module)

**Interfaces:**
- `script_profile(text) -> dict[str, float]`: shares of characters by Unicode script (via `regex` `\p{Script=...}`). `script_purity(text, expected: str) -> float`.
- `exact_dup_rate(texts) -> float`: sha256 of NFC + whitespace-collapsed text.
- `near_dup_rate(texts, *, shingle=5, num_perm=112, bands=14, rows=8, threshold=0.8) -> float`: datasketch MinHash LSH, with candidates verified by true Jaccard ≥ 0.8.
- `pii_hits(text) -> dict`: Aadhaar = 12 digits (optionally in 4-4-4 groups) passing the **Verhoeff** check; PAN `[A-Z]{5}\d{4}[A-Z]`; Indian mobile `(?:\+91[\s-]?)?[6-9]\d{9}`; email.
- `NgramIndex(n=13, code_n=20)` with `.add(text, kind)` and `.hits(text) -> int`: word n-grams for prose, whitespace-token n-grams for code, on NFC + lowercase text.
- `translationese_signals(text) -> dict`: type-token ratio and unigram entropy. LaBSE cross-lingual matching is deferred to the M3 plan (E5).
- `audit_sample(path, src: Source, benchmarks: NgramIndex) -> dict`, which feeds `write_cards` (Task 2).

- [ ] **Step 1: Write the failing tests.**
  - The Verhoeff check accepts a known-valid 12-digit test number generated by the algorithm in the test and rejects the same number with one digit changed.
  - MinHash: two documents at Jaccard 0.9 are flagged and two at 0.5 are not.
  - A planted canary GUID string inside a 13-word benchmark sentence gives `hits == 1`.
  - `script_purity("नमस्ते world", "Devanagari")` is between 0.4 and 0.7.
- [ ] **Step 2: Implement.** Expected: PASS.
- [ ] **Step 3: Build the benchmark index** from the evaluation-only registry entries that are open: MILU-1.5 test, Belebele hi/bn/ta/te, IndicQuest-v2, GSM8K test, HumanEval, MBPP and FLORES devtest. Store only the hashes in `data/bench_index.pkl`, never committed.
- [ ] **Step 4: Sample and audit every green or amber source that has a `sample` block.**
  - Up to 200M chars per source and language. The Mac disk budget is 40 GB in total; check `df -h` first.
  - Write `experiments/E1/results/audits.json`, regenerate `atlas/cards/`, and draw `atlas_map_{light,dark}.svg`: sources by origin × status, sized by measured clean chars.
- [ ] **Step 5: NOTES and PR** (Closes E1). Note the sources not sampled (red, hold, gated) with their reasons.

---

**Later plans (written when M0–M2 land):**
- **M3:** E5 filter bias and the LaBSE translationese filter.
- **M4:** E6, E7 and E10 proxy ablations. The training loop and mixture sampler are vendored and adapted from D6's `train_proxy.py`, `mixture.py` and `analyze.py`, and the Kaggle/Modal runners come in this milestone. The E0 Kaggle T4 probe moves here too: it reuses `measure_throughput` and needs no money.
- **M5:** E8 IPI and E9 alignment.
- **M6–M7:** the report, README, GIFs and Pages site.

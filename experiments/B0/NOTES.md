# B0: the English-first baseline of E6

[Pools and held-out slices](#pools-and-held-out-slices) · [Mac smoke run](#mac-smoke-run-task-11) ·
[B0 on Kaggle T4](#b0-on-kaggle-t4-measured) ·
[Batch request](BATCH_REQUEST.md) (Kaggle, the three batches as approved) · [Budget log](../BUDGET.md)

## Pools and held-out slices

**Setup.** All numbers are **measured**: counts from `results/pools.json`, times and memory from `run_pools.sh`'s own `/usr/bin/time`, unless a line says otherwise. Data: the shards `experiments/B0/run_pools.sh` builds under `data/B0/shards` (never committed). Tokenizer: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3` (research use only). Seed 1234. Hardware: Apple M6, 32 GB. Date: 2026-12-23 (UTC). A build with the downloads cached took 459 s and gave the same shard set sha256s as the build that downloaded them; peak memory footprint 7.6 GB.

B0 is English web 55 / code 15 / math-STEM 15 / Indic 15 (spec decision 8). One 100M-token run needs 55, 15, 15 and 15M tokens; each pool holds at least 1.1 times that, so a run reads a pool at most once. The pool sizes do not set the mix: the training mix file sets each lane's share of what is sampled.

### Train pools

| Pack | Lane | Target tokens | Tokens | Documents | Bytes (`.bin`) | Licence |
|---|---|---:|---:|---:|---:|---|
| `fineweb-edu` | english | 60,500,000 | 60,501,912 | 53,023 | 121,003,824 | ODC-By-1.0 |
| `code` | code | 16,500,000 | 16,532,704 | 11,344 | 33,065,408 | per repository (permissive only) |
| `finemath` | math_stem | 8,250,000 | 8,250,133 | 5,451 | 16,500,266 | ODC-By-1.0 |
| `pes2o` | math_stem | 8,250,000 | 8,266,132 | 2,866 | 16,532,264 | ODC-By-1.0 |
| `fineweb-2.hi` | indic | 2,536,832 | 2,537,169 | 3,786 | 5,074,338 | ODC-By-1.0 |
| `fineweb-2.bn` | indic | 2,121,173 | 2,121,287 | 3,058 | 4,242,574 | ODC-By-1.0 |
| `fineweb-2.mr` | indic | 1,400,211 | 1,400,568 | 1,831 | 2,801,136 | ODC-By-1.0 |
| `fineweb-2.te` | indic | 1,187,957 | 1,188,071 | 1,031 | 2,376,142 | ODC-By-1.0 |
| `fineweb-2.ta` | indic | 1,499,509 | 1,506,123 | 2,000 | 3,012,246 | ODC-By-1.0 |
| `fineweb-2.gu` | indic | 1,204,924 | 1,205,074 | 1,295 | 2,410,148 | ODC-By-1.0 |
| `fineweb-2.ur` | indic | 1,662,710 | 1,663,733 | 2,055 | 3,327,466 | ODC-By-1.0 |
| `fineweb-2.kn` | indic | 1,127,580 | 1,134,173 | 1,381 | 2,268,346 | ODC-By-1.0 |
| `fineweb-2.or` | indic | 884,823 | 885,514 | 1,817 | 1,771,028 | ODC-By-1.0 |
| `fineweb-2.ml` | indic | 1,249,412 | 1,249,603 | 1,582 | 2,499,206 | ODC-By-1.0 |
| `fineweb-2.pa` | indic | 1,012,346 | 1,013,128 | 1,165 | 2,026,256 | ODC-By-1.0 |
| `fineweb-2.as` | indic | 612,528 | 612,899 | 846 | 1,225,798 | ODC-By-1.0 |
| **16 shards** | | | **110,068,223** | **94,531** | **220,136,446** | |

Tokens by lane: english 60,501,912, code 16,532,704, math_stem 16,516,265, indic 16,517,342. Indic packs are sized by E4's alpha 0.3 shares (`indic_shares` in `results/pools.json`).

- `fineweb-edu`, `code`, `finemath` and the Indic packs are the first documents of E4's pools (seeded order, FLORES lines and E3's documents already removed). `code` takes an equal share of tokens from each of the eight languages.
- `pes2o` is a new sample of [peS2o](https://huggingface.co/datasets/allenai/peS2o) v2 (3,398 documents drawn, at the registry's revision, ODC-By).
- 94,531 documents, 94,516 distinct by text hash: the pools are not deduplicated against themselves or each other.
- **Tokenizer-training overlap.** The documents taken from E4's pools are also in the corpus the tokenizer was trained on (alpha 0.3 takes the same pools' first documents). This does not bias bpb comparisons between arms, which all use this tokenizer and these slices; it does mean bpb on these pools would not be a held-out number.

### Held-out eval slices

Up to 500 documents each, every document scored in full.

**Screening**, at build time, slice by slice in the order of the table. A candidate is dropped if:

1. it is a train document: same sha256 of the NFC text with whitespace collapsed;
2. at least 50% of its distinct 8-word shingles are in **one** train document (containment; words as in `bda.audit.text`, lower case; a document under 8 words is a single shingle, so it is caught only if the train document is that short too);
3. it duplicates a document already kept in this or an earlier slice: MinHash candidates over word 5-grams, verified at Jaccard 0.8 or more (`bda.audit.dup.NearDupIndex`; the first is kept).

A slice is then filled from further candidates of the same source (the same language file for `code`, the same Wikipedia file for `india_knowledge`); one that ran out would keep fewer. None did: all 18 have 500. The built shards of both splits are decoded and compared again: train ∩ eval is **0**, and no document is in two eval slices.

| Slice | Tokens | Documents | Dropped: half in a train document | Dropped: duplicate in slice | Dropped: duplicate across slices | Licence | Atlas status | Text |
|---|---:|---:|---:|---:|---:|---|---|---|
| `indic.hi` | 391,185 | 500 | 2 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 51,242 of 55,242 rows left after E5's |
| `indic.bn` | 354,834 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 55,078 of 59,078 rows left after E5's |
| `indic.mr` | 355,606 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 34,137 of 38,137 rows left after E5's |
| `indic.te` | 463,325 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 14,933 of 18,933 rows left after E5's |
| `indic.ta` | 342,058 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 37,100 of 41,100 rows left after E5's |
| `indic.gu` | 358,951 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 16,231 of 20,231 rows left after E5's |
| `indic.ur` | 328,313 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 45,136 of 49,136 rows left after E5's |
| `indic.kn` | 307,141 | 500 | 1 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 20,196 of 24,196 rows left after E5's |
| `indic.or` | 226,426 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 9,449 of 13,449 rows left after E5's |
| `indic.ml` | 378,341 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 30,542 of 34,542 rows left after E5's |
| `indic.pa` | 357,117 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 5,653 of 9,653 rows left after E5's |
| `indic.as` | 341,979 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 681 of 2,681 rows left after E5's |
| `en_global` | 336,053 | 500 | 0 | 0 | 0 | ODC-By-1.0 | not in the atlas | E5's spare FineWeb, non-`.in` hosts |
| `en_indian` | 350,995 | 500 | 0 | 0 | 0 | ODC-By-1.0 | not in the atlas | E5's spare FineWeb, `.in` hosts |
| `india_knowledge` | 570,204 | 500 | 0 | 1 | 0 | CC-BY-SA-4.0 | amber | English Wikipedia, 24,067 matching articles in 6 of 41 files |
| `code` | 1,091,807 | 500 | 38 | 0 | 0 | per repository (permissive only) | amber | E3's code, 62 or 63 files per language |
| `math` | 759,986 | 500 | 5 | 0 | 0 | ODC-By-1.0 | green | E3's FineMath |
| `agentic_json` | 170,989 | 500 | 0 | 10 | 0 | CC-BY-4.0 | amber, research only | E3's xLAM calls, eval only |
| **18 slices** | **7,485,310** | **9,000** | **46** | **11** | **0** | | | |

No candidate reached was an exact train document. The dropped counts are of the candidates read before each slice filled.

**Before the screen.** The first build (commit `e0ecc09`) excluded exact matches only. A review of it reported that 33 of its 500 `code` documents shared more than 50% with a train document, and 291 pairs within `agentic_json`. Measured once on that build with the screen above (not by `run_pools.sh`): half or more in one train document, `code` 34, `math` 5, `indic.hi` 2, `indic.kn` 1; duplicates at Jaccard 0.8 within `agentic_json`, 9.

**`india_knowledge` and page ids.** Rows are sorted by page id inside each Wikipedia file, so one file covers one stretch of ids, roughly one period of page creation; the file numbers do not follow the ids across the whole set (`train-00037` holds ids 379,233 to 1,300,580, `train-00003` 8,125,088 to 11,436,523). The first build scanned 2 files (the 19th and 25th of 41); this one takes an equal share from each of 6 files evenly spaced by file number (the 4th, 11th, 18th, 24th, 31st and 38th). The spread did **not** lower the share of first paragraphs that mention "village": 118 of 500, against 115 of 500 in the first build (measured once). The village share reflects the mix of India articles on English Wikipedia, not the order of the files. About a quarter of the slice still names a village; what the spread buys is that no one era decides it. The slice also got longer: 570,204 tokens against 345,814.

Limits of these slices:

- `agentic_json` still has much shared text: xLAM rows that offer the same tools repeat their schemas. The 0.8 Jaccard screen removes near copies, not that. Measured once on this build (not by `run_pools.sh`): 344 pairs of its documents have half or more of the smaller one's 5-grams in common. These documents are kept on purpose: removing them would gut the slice. The 500 documents are therefore not independent (241 of them are in at least one such pair, measured once), so a bootstrap over documents gives intervals that are too narrow; Task 10 flags the `agentic_json` confidence intervals as optimistic.
- `indic.as` had only the 681 FineWeb-2 test rows E5 had not taken; the Indic slices are text that passed FineWeb-2's own filters.
- `en_global` and `en_indian` are E5's 500 spares each, with nothing to refill from: a spare the screen dropped would leave the slice short. `.in` hosting is not proof of Indian authorship.
- `india_knowledge` keeps an article when its first paragraph has "India" or one of the 36 state and union territory names as whole words, so "Indian" alone does not count, and "Punjab" also names a province of Pakistan.
- `code` and `math` are the documents E3 measured, which E4's pools leave out.
- **Wikipedia's licence.** `india_knowledge` is recorded as CC-BY-SA-4.0: [dumps.wikimedia.org/legal.html](https://dumps.wikimedia.org/legal.html) gives CC BY-SA 4.0 (and the GFDL) for the text of the dumps `published`. The Hugging Face card of `wikimedia/wikipedia` still says CC-BY-SA-3.0 and GFDL `published`.
- Indian-language instruction and tool-call (IPI) slices are not here; they come in M5.

### Licences

`results/pools.json` gives every shard its `licence`, `research_only` and atlas `status`. `agentic_json` is research use only. `wikipedia`, `github-code-clean` and `xlam-60k` are amber; FineWeb has no atlas entry (its Hub licence tag is `odc-by`). The CC BY-SA text of `india_knowledge` is not committed to the public repo; it is uploaded only to the private Kaggle dataset, with licence notices, in batch 0 after owner approval.

## Mac smoke run (Task 11)

**It passed all four checks.** The numbers are in `results/smoke_mac.json` and `results/resume_check.json`, from one run of `bash experiments/B0/smoke_mac.sh` (about 40 min on this machine). It writes under `data/runs/smoke`, never in B0's own runs folder.

**Setup.** All numbers in the two tables are **measured**: proxy LM, 58,466,816 parameters, vocabulary 65,536; B0 mix sha256 988226e72a429b08cb34c024ebd7f4b7f17cda120bcb74ac9a1d100bf2f640e7; train shard set sha256 aa44390f2025c2ea69906f778569b07367214df963e4bcc4945cf4509e2d28fc; eval shard set sha256 82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95; tokenizer sha256 bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3; seed 1234; 9,994,240 tokens (610 steps of 16 x 1024), warmup 30, decay from step 518; Apple M6, 32 GB, on mains power (read when this was written); bf16 (Newton-Schulz bf16), torch 2.16.0; code 379ebce191; 2026-12-24 (UTC). The machine was in normal desktop use.

The spec's cross-check (reproduce D6's B0 seed-1234 bpb within seed noise) cannot be run with a different tokenizer and different data. The owner approved these four checks in its place.

| # | Check | Measured | Result |
|---|---|---|---|
| 1 | first-step loss within 0.5 of ln 65,536 = 11.090 | 11.191 | passed |
| 2 | mean loss of the last 100 steps at least 1 nat below that of the first 100 | 8.804 → 5.963, a fall of 2.841 | passed |
| 3 | each of the 18 eval slices has a lower bpb at the end than untrained | 18 of 18; smallest fall 0.070 bpb | passed |
| 4 | resumed from the control's step-500 checkpoint, each of the next 10 losses within 0.001; same batches and rates after it | largest difference 1.8e-04; batches and rates the same | passed |

Mean loss by 100 steps (the last group is 10 steps): 8.804, 7.220, 6.672, 6.428, 6.153, 5.983, 5.773.

| Slice | bpb, untrained | bpb, 10M tokens |
|---|---:|---:|
| `agentic_json` | 4.454 | 2.955 |
| `code` | 4.893 | 2.454 |
| `en_global` | 4.017 | 2.042 |
| `en_indian` | 3.944 | 2.032 |
| `india_knowledge` | 4.470 | 2.317 |
| `indic.as` | 1.960 | 1.407 |
| `indic.bn` | 1.701 | 1.159 |
| `indic.gu` | 2.032 | 1.423 |
| `indic.hi` | 1.884 | 1.134 |
| `indic.kn` | 1.794 | 1.724 |
| `indic.ml` | 1.660 | 1.210 |
| `indic.mr` | 1.734 | 1.207 |
| `indic.or` | 1.874 | 1.250 |
| `indic.pa` | 1.946 | 1.538 |
| `indic.ta` | 1.521 | 1.040 |
| `indic.te` | 1.882 | 1.364 |
| `indic.ur` | 2.652 | 1.745 |
| `math` | 4.849 | 2.284 |

These are not quality numbers: 10M tokens is a tenth of a B0 run. An untrained model's bpb differs between slices because their bytes a token differ, so compare a slice with itself only.

**The resume check, and what it took.** MPS is not bit for bit deterministic: two runs of the same command differ from step 2. The first form of check 4 stopped a run at step 300, resumed it and compared steps 301 to 610 with a separate uninterrupted run. Measured once with that form (commit `ab142e3`, not by `smoke_mac.sh` as it is now):

- two uninterrupted runs differ by up to 0.27 nat a step in steps 1–300 and 0.66 in steps 301–610 (final step 0.015);
- the stopped-and-resumed run differs from the control by up to 0.25 before its stop, when nothing had been resumed yet, and 0.72 after it (final step 0.036).

The first form (separate control, tolerance 2× two-control noise) failed as uninformative; this form was chosen after that failure, committed in `911f265`, and confirmed by the scripted run at `379ebce` (the same limit, with two more guards: both runs have the same code, and the resumed one holds the control's own checkpoint). The two runs compared share their state up to the checkpoint. In the scripted run the largest difference over the first 10 steps after it (the ones judged) is 1.8e-04, the first 4 of them identical, and over all 110 remaining steps 5.3e-04 (final step 3.9e-04). The script resumes once, so it gives no spread between resumes.

The 0.001 limit: over their first 10 steps, runs from a fresh start differed by up to 1.3e-4 (three probe runs) and 2.9e-4 (a probe against a full control), measured once.

That the check can fail was tried once, by hand, on the first attempt's step-500 checkpoint with Muon's momentum buffers set to zero: an identical loss at step 501, then a difference of 2.6e-2 at step 502 and up to 0.30 by step 508.

Reproducibility: on MPS, two runs of the same command (seed and shards the same, identical batches at all 610 steps) do not give identical results. Measured on two pairs, once each, at 10M tokens. Per-step loss, the first attempt's two uninterrupted runs (both at `ab142e3`): 0.019 nat apart on average in steps 1–300 and 0.035 in steps 301–610, up to 0.66 at one step, 0.033 in the mean of the last 100 steps and 0.015 at the last step. The second of those runs was not scored, so bpb comes from another pair, the first attempt's control and the scripted run's (commits `ab142e3` and `379ebce` differ in `src/` only in `analyze.py` and `smoke.py`): they end 0.019 bpb apart pooled, 0.021 in `indic_mean`, a median 0.014 a slice and at most 0.23 (`indic.kn`), with 14 of 18 slices further apart than δ's floor of 0.005, while the untrained models score the same (measured). So re-running the smoke should not reproduce its digits. Checks 1–3 passed in both runs, but the fall of `indic.kn` in check 3 was 0.299 bpb in one and 0.070 in the other, so that margin is not large against the noise. T4/CUDA was not tested in this smoke run (for T4 see [B0 on Kaggle T4](#b0-on-kaggle-t4-measured)). δ, the spread of B0's three seeds, includes whatever run-to-run noise the platform has along with the seed's; giving an arm and B0 the same seed does not cancel it, and compared runs must be on one platform.

This is a check within MPS noise. Bit-for-bit resume is shown on the CPU only (`test_resume_is_bit_for_bit`); neither has been shown on a T4.

## B0 on Kaggle T4 (measured)

**Setup.** All numbers in this section are **measured**: proxy LM, 58,466,816 parameters (58.5M), vocabulary 65,536; 100M tokens a run (99,991,552 = 6,103 steps of 16 x 1024); seeds 1234, 1235, 1236; WSD warmup 305 steps, decay from step 5,188; mix sha256 988226e72a429b08cb34c024ebd7f4b7f17cda120bcb74ac9a1d100bf2f640e7; tokenizer sha256 bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3; Kaggle T4 × 2, one run on each GPU; fp16, with Muon's Newton–Schulz in fp32; torch 2.11.0+cu130; 2026-12-24. Code `8acd378` for seeds 1234 and 1235, `fe48b55` for 1236 and its repeat (training was checked bit for bit identical between the two on CPU). The 18 slices above, 9,000 documents. Files: bpb by seed and δ in [results/delta.json](results/delta.json), the repeat in [results/repeat_diff.json](results/repeat_diff.json), the run manifests in [../M4/runs](../M4/runs) (the Kaggle username in their paths replaced by `KAGGLE_USERNAME`). All four runs finished with no resume.

Bits per byte, lower is better. **SD** is the sample SD over the three seeds, **δ** = max(0.005, 2 × SD), fixed now, before any arm is read. **Repeat** is seed 1236 trained a second time minus its first run.

| Slice | Mean bpb, 3 seeds | SD | δ | δ at the floor | Repeat (replica − run) |
|---|---:|---:|---:|---|---:|
| `indic.hi` | 0.7536 | 0.0013 | 0.0050 | yes | +0.0004 |
| `indic.bn` | 0.7651 | 0.0023 | 0.0050 | yes | -0.0009 |
| `indic.mr` | 0.7620 | 0.0020 | 0.0050 | yes | +0.0002 |
| `indic.te` | 0.8608 | 0.0029 | 0.0059 | no | +0.0015 |
| `indic.ta` | 0.6725 | 0.0014 | 0.0050 | yes | +0.0006 |
| `indic.gu` | 0.8660 | 0.0034 | 0.0067 | no | -0.0038 |
| `indic.ur` | 1.1618 | 0.0210 | 0.0420 | no | +0.0044 |
| `indic.kn` | 0.7909 | 0.0032 | 0.0065 | no | +0.0041 |
| `indic.or` | 0.7930 | 0.0064 | 0.0128 | no | -0.0010 |
| `indic.ml` | 0.7320 | 0.0007 | 0.0050 | yes | -0.0007 |
| `indic.pa` | 0.8501 | 0.0029 | 0.0059 | no | -0.0016 |
| `indic.as` | 0.8711 | 0.0019 | 0.0050 | yes | +0.0006 |
| `en_global` | 1.5113 | 0.0006 | 0.0050 | yes | +0.0007 |
| `en_indian` | 1.4464 | 0.0009 | 0.0050 | yes | -0.0001 |
| `india_knowledge` | 1.5562 | 0.0043 | 0.0086 | no | -0.0017 |
| `code` | 0.9824 | 0.0012 | 0.0050 | yes | -0.0023 |
| `math` | 1.3201 | 0.0009 | 0.0050 | yes | +0.0023 |
| `agentic_json` \* | 1.4220 | 0.0023 | 0.0050 | yes | +0.0100 |
| **`indic_mean`** | 0.8232 | 0.0026 | 0.0052 | no | +0.0003 |
| **`pooled`** | 0.9275 | 0.0018 | 0.0050 | yes | +0.0002 |

\* `agentic_json`: documents not independent, so a confidence interval over documents is optimistic.

δ is at the floor on 11 of the 18 slices and on `pooled`. It is above it on `india_knowledge`, `indic.gu`, `indic.kn`, `indic.or`, `indic.pa`, `indic.te`, `indic.ur` and `indic_mean`; the widest is `indic.ur` (0.0420), then `indic.or` (0.0128).

`indic.ur`'s width comes mostly from seed 1234 (1.1857 against 1.1462 and 1.1536); δ stays as the frozen rule gives it.

### Same-seed repeat

One pair, seed 1236 (both runs in session B, one a GPU). The replica ended +0.0002 bpb from the run pooled and +0.0003 in `indic_mean`. One slice of 18 differs by more than 0.005: `agentic_json`, +0.0100. The next largest are `indic.ur` +0.0044, `indic.kn` +0.0041 and `indic.gu` −0.0038.

The Mac pair of the [smoke run](#mac-smoke-run-task-11) ended 0.019 bpb apart pooled and up to 0.23 on one slice, with 14 of 18 slices further apart than 0.005. So T4 at 100M repeated far more closely than MPS at 10M did. The two differ in device, precision, torch and run length, so this does not say which of these made the difference.

What it says about δ:

- Pooled, `indic_mean` and the two widest slices (`indic.ur`, `indic.or`): the repeat difference is well under the seed SD, so this one pair gives no sign that run-to-run noise is most of the spread there.
- Not on every slice: on 7 of 18 the repeat difference is as large as the seed SD or larger (`agentic_json`, `code`, `math`, `en_global`, `indic.kn`, `indic.gu`, `indic.ml`).
- On `agentic_json` this one repeat (0.0100) is twice δ (0.0050). A difference of δ on that slice can come from running the same seed again, so read its verdicts with care.

One pair is one sample of the run-to-run noise, not its spread.

### Hours

Kaggle's quota: session A (seeds 1234, 1235) 2.36 h, session B (seed 1236 and its repeat) 2.24 h, **4.60 of the 6.0 h** approved for batch 2; the probe (batch 1) took 0.29 h before it ([budget log](../BUDGET.md)).

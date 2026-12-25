# Kaggle budget: the T4 cut decision (25 December 2026)

**Decision (owner, 25 Dec): (1) all of Tier 3 and (2) A5's 31B leg are cut. Cuts (3)–(5) are held.**

**Trigger.** E0's rule ([spec](../specs/2026-12-22-bharat-data-atlas-design.md), line 134): if T4 < 15k tok/s, apply the cut order before any study. E0 `measured` 12,985 tok/s on the slower GPU and 13,883 on the other. The cut order's own trigger (line 406, < 20k) is also met.

**Weekly budget.** About 30 free GPU-hours a week `estimate` (confirmed by the owner; read on kaggle.com before each push) × 6 Kaggle weeks (30 Dec–9 Feb 2027) × 0.9 (10% kept for reruns) = **162.0 usable session-hours** `estimate`. Week 1's unused quota (30 − 4.89 `measured` = 25.11 h) is not counted; it is buffer.

## Setup

What: Kaggle T4 × 2 session-hours per study still to run. Data: `experiments/budget_plan.yaml` (spec "Run budget" rows; B0 done; E6 at the owner's **14 arms**, not the spec's 16). Rate: 12,985 tok/s `measured` (`experiments/E0/calibration.json`: Tesla T4, fp16, Newton–Schulz fp32, torch 2.11.0+cu130, tokenizer sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`, 2026-12-24). Overheads and generation hours are `estimate`s, so **every figure below is an `estimate`**. Seeds: none (arithmetic). Date: 2026-12-25.

`python -m bda.proxy.budget --plan experiments/budget_plan.yaml --tok-s 12985 --weekly 30 --weeks 6 --reserve 0.10`

| Study | Tier | Runs × tokens | Session-h | Cut |
|---|---|---|---:|---|
| E6 sources | 1 | 28 × 100M | 33.31 | – |
| E6 third seeds | 1 | 5 × 100M | 7.14 | 4 |
| E7 | 1 | 12 × 100M | 14.04 | – |
| E13 | 1 | 10 × 100M | 11.70 | – |
| E14 | 1 | 8 × 100M | 9.36 | – |
| E16 | 1 | 4 × 100M | 4.68 | – |
| E17 | 1 | 8 × 100M | 9.36 | – |
| E18 | 1 | 12 × 15M | 2.63 | – |
| E21 25M | 1 | 12 × 25M | 3.91 | – |
| E21 300M | 1 | 6 × 300M | 19.85 | 3 (→ 6 × 200M) |
| E11 core | 1 | 16 × 30M | 6.03 | – |
| E11 anneal-vs-full | 1 | 2 × 100M | 2.34 | – |
| E10 a/b | 2 | 4 × 100M | 4.68 | 5 |
| E17b | 2 | 4 × 100M | 4.68 | 5 |
| E22 | 2 | 2 × 100M | 2.34 | – |
| E11 A4/A5-12B/A6/A8 | 2 | 8 × 30M | 8.07–15.07 | – |
| E11 A5-31B | 2 | 2 × 30M | 4.84–9.84 | 2 |
| E11-D | 2 | 8 × 30M | 3.07 | – |
| E10c/d | 3 | 4 × 100M | 4.68 | 1 |
| E23 | 3 | 2 × 100M | 2.34 | 1 |
| E11 A9 | 3 | 4 × 30M | 2.58–3.58 | 1 |
| Tier 1 |  |  | 124.33 |  |
| Tier 2 |  |  | 27.67–39.67 |  |
| Tier 3 |  |  | 9.60–10.60 |  |
| all |  |  | 161.60–174.60 |  |

**Walk.** The order stops at the first step whose **high** total fits in 162.0. After cut 1: 152.00–164.00. At the low generation estimate cut 1 alone fits (152.00); cut 2 is needed only at the high end, by 2.00 h. After cut 2: **147.16–154.16**, slack 7.84–14.84. Held: (3) E21 300M → 200M, saves 6.42; (4) E6 third seeds, 7.14; (5) E10 a/b and E17b, 9.36.

**Re-walk rule.** After every batch, run the command again with:

- `--used`: actual session-hours spent **from 30 Dec**. Week 1's hours (the 4.89 h so far, and E6-1 if it runs by 29 Dec) are outside the 162.
- `--done`: studies whose runs exist, whenever they ran; a partly run study as `NAME=runs done` (e.g. `"E6 sources=14"`), so its runs are not priced twice.
- `--generated NAME` (or `generated: true` in the plan file): once a study's pool is generated, its generation hours are spent and are not charged again.

The approved cuts (`approved_cuts: [1, 2]` in the plan file) are applied by every walk, whatever the hours say. If the high total still exceeds what is left, the walk names the next held cut; it is proposed to the owner before the next batch.

**The alternative the owner may choose instead.** If Kaggle work must end by 19 Jan, the spec's fallback (line 422) applies: Tier 1 only, E21 at 25M/100M (no 300M runs), and E6 third seeds go too. At these figures that still does not fit: it needs 97.34 h (= 124.33 − 19.85 − 7.14), and the 3 weeks hold 81.0 (`--weeks 3`), so more would have to go.

# Cloud budget

Kaggle GPU session-hours by week, and Modal spend. A batch is logged here with its estimate **before** it is launched, and only after the owner's written yes; the actual hours are filled in after it. Real money spent: $0.

| Week | Batch | What | GPU | Session-hours, expected | Session-hours, ceiling to approve | Session-hours, actual | Owner's yes | Modal spend |
|---|---|---|---|---:|---:|---:|---|---:|
| 1 (23–29 Dec 2026) | 0 | upload the private dataset `bda-b0-shards` | none | 0 | 0 | 0 | yes, 24 Dec 2026 (owner, in writing) | $0 |
| 1 (23–29 Dec 2026) | 1 | E0 probe | T4 × 2 | ≤ 0.75 `estimate` | 1.0 | 0.29 `measured` (Kaggle quota) | yes, 24 Dec 2026 (owner, in writing) | $0 |
| 1 (23–29 Dec 2026) | 2 | B0, 3 seeds, 2 sessions + same-seed repeat of 1236 on session B's second GPU (no extra hours) | T4 × 2 | ≈ 4.5 `estimate` (12,985 tok/s `measured`) | 6.0 | 4.60 `measured` (A 2.36 + B 2.24, Kaggle quota) | yes, 24 Dec 2026 (owner, in writing) | $0 |
| 1 (23–29 Dec 2026) | E6-0 | upload the private dataset `bda-e6-shards` (624 files, 563 MB) | none | 0 | 0 | | yes, 26 Dec 2026 (owner's written yes in chat) | $0 |
| 1 (23–29 Dec 2026) | E6-1 | pilot: `E6-sangraha-verified`, seeds 1234 and 1235, and B0's curve points; 1 session, pinned at `a19688b88f5f776b6e42118838a43171fee8164c` | T4 × 2 | 2.5 `estimate` | 3.0 | 2.22 `measured` (`session_report.json` `elapsed_h`; the Kaggle quota page was not read) | yes, 26 Dec 2026 (owner's written yes in chat) | $0 |

The requests are in [B0/BATCH_REQUEST.md](B0/BATCH_REQUEST.md) and [E6/BATCH_REQUEST.md](E6/BATCH_REQUEST.md).

## Plan to 9 Feb

The E6 batches of the M4 plan; none is approved by being listed here, and each is logged as a batch in the table above only after the owner's yes. Session-hours are `estimate`s from 12,985 tok/s `measured` (E0, Tesla T4, fp16); rows follow the M4 plan's batch ladder (not the spec's calendar). The budget for all studies to 9 Feb, and what was cut to fit it, is in [the cut decision](../docs/decisions/2026-12-25-kaggle-cut-order.md), with its [setup line](../docs/decisions/2026-12-25-kaggle-cut-order.md#setup).

| Week | Batch | What | Session-hours, expected | Session-hours, ceiling to approve |
|---|---|---|---:|---:|
| 1 (23–29 Dec 2026) | E6-0 | upload the private dataset `bda-e6-shards` | 0 | 0 |
| 1 (23–29 Dec 2026) | E6-1 | pilot: one arm, 2 seeds, and B0's curve points | 2.5 | 3.0 |
| before E6-2 | E6-0b | new version of the private dataset `bda-e6-shards` with the control's packs | 0 | 0 |
| 2 (30 Dec–5 Jan) | E6-2 | the dilution control and the other six Indic-web arms, 2 seeds each | 15.5 | 21.0 |
| 3 (6–12 Jan) | E6-3 | the other seven arms, 2 seeds each | 16.7 | 21.0 |
| 3–4 (6–19 Jan) | E6-4 | third seed of the top 5 arms and the control, only while cut 4 is held | 7.1 | 9.0 |

**E6 is 15 arms since 26 Dec 2026** (the 14 sources and a dilution control, [E6/frozen.md](E6/frozen.md)). E6-2's expected hours are an `estimate` from the pilot's `measured` 2.22 h a two-run session, × 7.

**Re-walk after E6-1** (26 Dec 2026; `estimate`, at the cut decision's 12,985 tok/s): `python -m bda.proxy.budget --plan experiments/budget_plan.yaml --tok-s 12985 --weekly 30 --weeks 6 --reserve 0.10 --done "E6 sources=2"`. E6-1 ran in week 1, so its runs are in `--done` and its 2.22 h are not in `--used`. After the approved cuts 1 and 2: **147.16–154.16 session-h of 162.0** (slack 7.84–14.84); E6 sources 28 runs left (33.31 h), third seeds 6 runs (7.14 h). Cuts 3, 4 and 5 stay held.

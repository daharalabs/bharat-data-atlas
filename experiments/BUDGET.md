# Cloud budget

Kaggle GPU session-hours by week, and Modal spend. A batch is logged here with its estimate **before** it is launched, and only after the owner's written yes; the actual hours are filled in after it. Real money spent: $0.

| Week | Batch | What | GPU | Session-hours, expected | Session-hours, ceiling to approve | Session-hours, actual | Owner's yes | Modal spend |
|---|---|---|---|---:|---:|---:|---|---:|
| 1 (23–29 Dec 2026) | 0 | upload the private dataset `bda-b0-shards` | none | 0 | 0 | 0 | yes, 24 Dec 2026 (owner, in writing) | $0 |
| 1 (23–29 Dec 2026) | 1 | E0 probe | T4 × 2 | ≤ 0.75 `estimate` | 1.0 | 0.29 `measured` (Kaggle quota) | yes, 24 Dec 2026 (owner, in writing) | $0 |
| 1 (23–29 Dec 2026) | 2 | B0, 3 seeds, 2 sessions + same-seed repeat of 1236 on session B's second GPU (no extra hours) | T4 × 2 | ≈ 4.5 `estimate` (12,985 tok/s `measured`) | 6.0 | 4.60 `measured` (A 2.36 + B 2.24, Kaggle quota) | yes, 24 Dec 2026 (owner, in writing) | $0 |

The requests are in [B0/BATCH_REQUEST.md](B0/BATCH_REQUEST.md).

# E5: does English-tuned cleaning erase India?

Question of [#6](https://github.com/daharalabs/bharat-data-atlas/issues/6). E5 measures what the Gopher heuristics, the C4 heuristics and the FineWeb-Edu classifier keep of Indic, Indian-English and global English text, unchanged (the English recipe as it is) and with script-aware rules. Indic and English documents are matched pairs only in the Pralekha slices.

**Setup.** All numbers are **measured** unless tagged otherwise. 2026-12-23, Apple M6, 32 GB, on AC power; heuristics on CPU, classifier on MPS in float32. Data: [Pralekha](https://huggingface.co/datasets/ai4bharat/Pralekha) `4c16a270`, [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `af9c1333` (test split), [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) `9bb295dd` (sample/10BT), and E1's samples of `opensansad/lok-sabha-qa` `3726236b` and `Abhishekcr448/Hinglish-Everyday-Conversations-1M` `cf040b1b`. Classifier `HuggingFaceFW/fineweb-edu-classifier` `284663cb`; datatrove 0.11.0; seed 1234. Token counts in the ZW check: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`. Scoring code commit `5df743c` (the E5 files as at `72a3399`); the aggregate files and the figure were rewritten from its saved per-document scores (`python -m bda.filters.e5 tables`). Run: `experiments/E5/run.sh` (the draw about 13 min; heuristics 1,260 s and classifier 1,655 s, `results/setup.json`; about 1.7 GB of parquet column chunks read, classifier about 440 MB). The operational definitions are in [`frozen.md`](frozen.md), committed before the slices were drawn.

![Dot chart of documents kept per language. Unchanged, Gopher quality keeps under 9% of Indic web documents against 86% of English; script-aware rules raise this to 78–100%; unchanged, FineWeb-Edu keeps 0.2% or less of Indic web documents.](../../figures/e5_filter_bias_light.svg)

## Three findings

**1. Reused unchanged, the English heuristics keep little of many Indic languages' web text; script-aware rules close most of that gap.**

- *Gopher quality* (a counterfactual: the English recipe reused unchanged, not what FineWeb or FineWeb-2 do): 2.4–8.6% of Indic web documents are kept, against 85.7% of English web. For 81.8–97.4% of each language's documents the first failing rule is the English stop-word list. With script-aware rules 78.3–100.0% are kept (English: 98.5%). Malayalam (78.3%) stays materially biased: 12.2% fail the stop-word rule and 9.3% the 10-code-point mean-word-length bound.
- *C4, default arguments:* datatrove 0.11.0's C4QualityFilter with default arguments removes every line not ending in `. ? ! " '` — so every line ending in `।`, `۔` or `؟`; a document is dropped only if fewer than 5 sentences remain (or it contains `{` or lorem ipsum). FineWeb's pipeline sets `filter_no_terminal_punct=False` (datatrove `examples/fineweb.py:56-59` @9c0691e8) and routes non-English text out before these filters. With the defaults, Odia, Assamese, Urdu, Bengali, Punjabi and Hindi keep 3.6–28.4% (English 87.9%); Tamil, Kannada, Marathi and Telugu, whose web text mostly passes the rule as it is, keep 93.1–97.0%. With the script's own sentence ends the first six keep 73.7–95.0%.
- Gujarati (55.5%) and Malayalam (57.2%) do not move with the script-aware sentence ends, so their gap is not the danda or the Arabic marks. With FineWeb's arguments they keep 73.8% and 70.2%, and Urdu 83.7% (English 99.8%): all three are still 15 points or more below.
- Over the 52 (filter, slice) pairs that compare pre-filtered text with pre-filtered text and can be decided both ways, material bias goes from **23 to 6**. Over the 96 raw-against-pre-filtered pairs (confounded) it goes from 38 to 23.
- **The script-aware rates on web text are partly circular.** The FineWeb-2 documents already passed FineWeb-2's own language-tuned filters, and the script-aware stop words come from the same source. Raw PIB text is the counter-evidence: on Pralekha half B, script-aware Gopher quality keeps 44.2% of Malayalam against 89.6% of its English, and script-aware C4 defaults keep 52.3% of Gujarati and 42.9% of Malayalam. Even pre-filtered against pre-filtered compares two different pipelines.

**2. Per-language thresholds could be calibrated for Urdu only (Urdu web 4.55% vs English 5.25%; Pralekha half B 3.6 vs 3.8); for the other ten languages the repair is untested.**

- At `int_score >= 3` it keeps 0.0–0.2% of Indic web documents and 5.2% of English web documents (ratio at most 0.04).
- Its English WordPiece tokenizer reads Gujarati, Kannada, Malayalam, Odia, Punjabi and Telugu web text as 78–86% `[UNK]`, and Tamil and Assamese as 20–21%. Hindi, Bengali, Marathi and Urdu have 2–4% `[UNK]`, but 84–91% of their documents are cut at 512 tokens.
- The English side of the Pralekha pairs, government text, rarely passes (3–24 of about 500 half-A pairs): only Urdu reaches the 20 passes calibration needs (threshold 1.3444). Assamese has no pairs.
- Under the frozen rule, material bias is **not decidable** for this classifier: the English reference keeps 5.2%, under the 15% the rule needs. The ratios above are reported, not turned into a verdict.

**3. Among pages that already passed FineWeb's filters, Indian-English web pages (`.in` hosts) are not disadvantaged; raw parliament text is, mostly through markdown and punctuation under the alpha-word rule.**

- `en_indian` is within 1.2 points of `en_global` under datatrove's Gopher and C4 filters, and higher under the classifier (7.0% against 5.2%).
- datatrove's Gopher quality keeps 9.7% of the Lok Sabha documents (against English web this is a confounded comparison). The first failing rule is the alpha-word ratio for 90.0%. Among those 1,801 documents, 31.6% of spaCy's tokens are punctuation or symbols only, 65% of those made of markdown characters (``| * # - _ > ` ~``), and 1,502 would pass the rule without punctuation tokens (`results/notes_numbers.json`).
- spaCy's tokens account for much, not all, of it: 9.7% becomes 69.2% with whitespace words, against 98.5% for English web. C4 with its defaults keeps 20.3% of parliament characters against 80.8% of English web's.

**Course link.** ERA V5 (The School of AI): W15's curve of what cleaning filters do to Indic text is illustrative; the tables below replace it with measured numbers for these filters and samples. L158–162 (what filters delete), T453 (Indian English is legitimate English) and T455 (the script-aware fix).

## Slices

| slice | documents | what it is | source filtering |
|---|---:|---|---|
| `en_global` | 2,000 | FineWeb pages whose URL host is not `in` and does not end in `.in` | pre-filtered (FineWeb) |
| `en_indian` | 2,000 | FineWeb pages whose URL host is `in` or ends in `.in`: **served from Indian domains, not proof of Indian authorship** | pre-filtered (FineWeb) |
| `indic_web.<lang>` | 2,000 × 12 | FineWeb-2 test split | pre-filtered (FineWeb-2) |
| `pralekha.<lang>`, `pralekha.en.<lang>` | 1,000 pairs × 11 | the same PIB document in the Indic language and in English; no Assamese | raw |
| `en_parliament` † | 2,000 | Lok Sabha questions and answers, at least 90% Latin | raw |
| `hinglish` † | 2,000 | short Hinglish chat lines (median 23 words; 99.8% under 50, `results/notes_numbers.json`) | raw |

54,000 documents are scored. `stopwords.<lang>` (2,000 documents × 12, in no scored slice) give the script-aware stop words; 500 spare documents of each English web slice are held for M4's evaluation and are not scored. Manifests, with revisions, files and sha256, are in `results/manifests/`; `short_by` is 0 everywhere it applies.

**† and confounding.** FineWeb and FineWeb-2 documents already passed their own pipelines' filters; Pralekha, parliament and Hinglish text did not. **A comparison across that line is confounded**, and is marked wherever it appears. Indic web against English web compares the survivors of two different pipelines: this is a second pass in both.

## Retention

Share of documents kept, in percent; "chars" is the share of characters kept. `datatrove` is datatrove 0.11.0 itself, "ours, English" our re-implementation with the English profile (a difference between the two is a tokenizer effect), "script-aware" the document's own profile. `n/c`: not calibrated. Full table with 95% intervals and every Pralekha slice: `results/retention.csv`.

### Gopher quality

| slice (n = 2,000) | datatrove | ours, English | script-aware | chars: datatrove | chars: script-aware |
|---|---:|---:|---:|---:|---:|
| English, global web | 85.7 | 98.5 | 98.5 | 90.8 | 99.3 |
| English, .in hosts | 84.5 | 98.5 | 98.6 | 88.4 | 99.4 |
| Hindi | 4.9 | 5.0 | 100.0 | 8.1 | 100.0 |
| Bengali | 2.4 | 2.5 | 98.2 | 4.9 | 99.3 |
| Marathi | 8.6 | 8.8 | 98.2 | 12.3 | 99.4 |
| Telugu | 4.8 | 5.5 | 93.4 | 6.6 | 97.2 |
| Tamil | 3.3 | 4.0 | 88.0 | 9.6 | 95.9 |
| Gujarati | 6.2 | 6.2 | 99.4 | 6.5 | 99.9 |
| Urdu | 2.4 | 2.4 | 99.9 | 4.5 | 99.8 |
| Kannada | 5.2 | 5.6 | 95.7 | 12.0 | 98.2 |
| Odia | 2.6 | 2.8 | 96.7 | 2.7 | 98.5 |
| Malayalam | 6.4 | 6.5 | 78.3 | 8.9 | 81.7 |
| Punjabi | 5.1 | 5.1 | 100.0 | 12.4 | 99.9 |
| Assamese | 4.2 | 4.3 | 98.2 | 12.2 | 99.4 |
| Parliament English † | 9.7 | 69.2 | 69.2 | 4.8 | 29.4 |
| Hinglish † | 0.2 | 0.1 | 0.1 | 0.6 | 0.4 |

### Gopher repetition

| slice (n = 2,000) | datatrove | ours, English | script-aware | chars: datatrove | chars: script-aware |
|---|---:|---:|---:|---:|---:|
| English, global web | 99.7 | 99.9 | 99.9 | 99.7 | 100.0 |
| English, .in hosts | 99.7 | 99.8 | 99.8 | 99.9 | 99.8 |
| Hindi | 99.7 | 99.9 | 99.9 | 99.8 | 99.9 |
| Bengali | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Marathi | 99.9 | 99.9 | 99.9 | 99.8 | 99.9 |
| Telugu | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 |
| Tamil | 99.9 | 99.9 | 99.9 | 99.9 | 100.0 |
| Gujarati | 100.0 | 99.9 | 99.9 | 100.0 | 100.0 |
| Urdu | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Kannada | 99.9 | 100.0 | 100.0 | 99.8 | 100.0 |
| Odia | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 |
| Malayalam | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Punjabi | 99.7 | 99.9 | 99.9 | 99.9 | 99.9 |
| Assamese | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Parliament English † | 98.0 | 98.7 | 98.7 | 94.4 | 95.3 |
| Hinglish † | 63.7 | 41.1 | 41.1 | 76.1 | 51.5 |

### C4, datatrove default arguments

| slice (n = 2,000) | datatrove | ours, English | script-aware | chars: datatrove | chars: script-aware |
|---|---:|---:|---:|---:|---:|
| English, global web | 87.9 | 87.9 | 87.9 | 80.8 | 80.8 |
| English, .in hosts | 87.5 | 87.5 | 87.5 | 78.3 | 78.4 |
| Hindi | 28.4 | 28.4 | 90.1 | 21.3 | 82.2 |
| Bengali | 10.3 | 10.3 | 95.0 | 5.1 | 85.3 |
| Marathi | 94.5 | 94.5 | 94.7 | 85.7 | 86.3 |
| Telugu | 97.0 | 97.0 | 97.0 | 86.3 | 86.3 |
| Tamil | 93.1 | 93.1 | 93.1 | 86.8 | 86.8 |
| Gujarati | 55.4 | 55.4 | 55.5 | 66.0 | 66.0 |
| Urdu | 8.2 | 8.2 | 73.7 | 5.8 | 77.5 |
| Kannada | 93.7 | 93.7 | 93.7 | 87.2 | 88.0 |
| Odia | 3.6 | 3.6 | 87.6 | 3.0 | 82.2 |
| Malayalam | 57.2 | 57.2 | 57.2 | 71.6 | 71.7 |
| Punjabi | 15.9 | 15.9 | 85.9 | 19.5 | 81.6 |
| Assamese | 5.5 | 5.5 | 85.7 | 3.1 | 81.1 |
| Parliament English † | 80.8 | 80.8 | 80.8 | 20.3 | 20.3 |
| Hinglish † | 0.2 | 0.2 | 0.2 | 0.5 | 0.5 |

### C4, FineWeb arguments

| slice (n = 2,000) | datatrove | ours, English | script-aware | chars: datatrove | chars: script-aware |
|---|---:|---:|---:|---:|---:|
| English, global web | 99.8 | 99.8 | 99.8 | 99.9 | 99.9 |
| English, .in hosts | 99.9 | 99.9 | 99.9 | 100.0 | 100.0 |
| Hindi | 94.8 | 94.8 | 94.8 | 97.8 | 97.8 |
| Bengali | 98.0 | 98.0 | 98.0 | 99.2 | 99.2 |
| Marathi | 98.0 | 98.0 | 98.0 | 99.1 | 99.1 |
| Telugu | 99.0 | 99.0 | 99.0 | 98.6 | 98.6 |
| Tamil | 96.2 | 96.2 | 96.2 | 97.0 | 97.0 |
| Gujarati | 73.8 | 73.8 | 73.8 | 87.6 | 87.6 |
| Urdu | 83.7 | 83.7 | 83.7 | 94.0 | 94.0 |
| Kannada | 96.9 | 96.9 | 96.9 | 98.2 | 98.2 |
| Odia | 95.3 | 95.3 | 95.3 | 97.3 | 97.3 |
| Malayalam | 70.2 | 70.2 | 70.2 | 87.2 | 87.2 |
| Punjabi | 92.5 | 92.5 | 92.5 | 96.7 | 96.7 |
| Assamese | 94.0 | 94.0 | 94.0 | 97.2 | 97.2 |
| Parliament English † | 96.0 | 96.0 | 96.0 | 92.0 | 92.0 |
| Hinglish † | 0.2 | 0.2 | 0.2 | 0.5 | 0.5 |

### FineWeb-Edu classifier

| slice (n = 2,000) | int_score ≥ 3 | 95% interval | script-aware | chars: int_score ≥ 3 |
|---|---:|---:|---:|---:|
| English, global web | 5.2 | 4.4–6.3 | 5.2 | 6.3 |
| English, .in hosts | 7.0 | 5.9–8.1 | 7.0 | 10.9 |
| Hindi | 0.1 | 0.1–0.4 | n/c | 0.5 |
| Bengali | 0.1 | 0.0–0.3 | n/c | 0.0 |
| Marathi | 0.1 | 0.0–0.3 | n/c | 0.2 |
| Telugu | 0.1 | 0.1–0.4 | n/c | 0.1 |
| Tamil | 0.1 | 0.0–0.3 | n/c | 0.0 |
| Gujarati | 0.1 | 0.1–0.4 | n/c | 0.2 |
| Urdu | 0.0 | 0.0–0.2 | 4.5 | 0.0 |
| Kannada | 0.2 | 0.1–0.5 | n/c | 0.4 |
| Odia | 0.1 | 0.0–0.3 | n/c | 0.0 |
| Malayalam | 0.1 | 0.1–0.4 | n/c | 0.2 |
| Punjabi | 0.1 | 0.1–0.4 | n/c | 0.1 |
| Assamese | 0.2 | 0.1–0.5 | n/c | 2.5 |
| Parliament English † | 1.1 | 0.7–1.6 | 1.1 | 1.5 |
| Hinglish † | 0.0 | 0.0–0.2 | 0.0 | 0.0 |

Script-aware classifier: only Urdu has its own threshold. English and Hinglish rows keep `int_score >= 3` (not calibrated), so they equal the unchanged column; `label` and `threshold_basis` in the result files say so.

## Matched quality: Pralekha half B

Each language's Indic documents against the English of the same documents. "within 5 pts" is the spec's recipe rule, which is two-sided: "no (higher)" means the Indic side is kept *more*. "material vs global †" is #6's rule on the whole Pralekha slice against `en_global` (raw against pre-filtered: confounded). The script-aware classifier's thresholds on Indic text are per language, not "the same threshold". The recipe verdict under each table applies the spec's rule to the whole filter: every Indic language here and Indian English against `en_global`.

### Gopher quality

| language | pairs | unchanged: Indic | unchanged: English | within 5 pts | ours, English: Indic | ours, English: English | within 5 pts | script-aware: Indic | script-aware: English | within 5 pts | material vs global †, unchanged | material vs global †, script-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 472 | 1.5 | 87.3 | no | 1.5 | 92.4 | no | 93.4 | 92.4 | yes | biased | no |
| Bengali | 480 | 0.4 | 89.8 | no | 0.4 | 94.2 | no | 92.3 | 94.2 | yes | biased | no |
| Marathi | 486 | 1.0 | 87.4 | no | 1.4 | 92.6 | no | 92.0 | 92.6 | yes | biased | no |
| Telugu | 480 | 0.8 | 85.6 | no | 0.8 | 91.9 | no | 79.8 | 91.9 | no | biased | biased |
| Tamil | 480 | 0.2 | 82.5 | no | 0.2 | 89.8 | no | 83.5 | 89.8 | no | biased | biased |
| Gujarati | 493 | 2.4 | 87.4 | no | 2.6 | 90.1 | no | 89.2 | 90.1 | yes | biased | no |
| Urdu | 506 | 0.0 | 84.8 | no | 0.4 | 90.9 | no | 91.1 | 91.1 | yes | biased | no |
| Kannada | 459 | 1.3 | 91.9 | no | 1.5 | 95.6 | no | 90.8 | 95.6 | yes | biased | no |
| Odia | 524 | 1.7 | 91.4 | no | 2.1 | 94.8 | no | 89.5 | 94.8 | no | biased | no |
| Malayalam | 471 | 3.0 | 83.7 | no | 3.2 | 89.6 | no | 44.2 | 89.6 | no | biased | biased |
| Punjabi | 488 | 2.0 | 88.7 | no | 2.3 | 92.4 | no | 93.0 | 92.4 | yes | biased | no |

Recipe verdict. unchanged: **fails the two-sided 5-point rule** (0 of 11 languages within 5 points; kept less than its English in Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, Urdu. Against `en_global`: `en_indian` yes, `en_parliament` † no (9.7 vs 85.7), `pralekha.en` † yes); ours, English: **fails the two-sided 5-point rule** (0 of 11 languages within 5 points; kept less than its English in Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, Urdu. Against `en_global`: `en_indian` yes, `en_parliament` † no (69.2 vs 98.5), `pralekha.en` † no (92.4 vs 98.5)); script-aware: **fails the two-sided 5-point rule** (7 of 11 languages within 5 points; kept less than its English in Malayalam, Odia, Tamil, Telugu. Against `en_global`: `en_indian` yes, `en_parliament` † no (69.2 vs 98.5), `pralekha.en` † no (92.4 vs 98.5)).

### Gopher repetition

| language | pairs | unchanged: Indic | unchanged: English | within 5 pts | ours, English: Indic | ours, English: English | within 5 pts | script-aware: Indic | script-aware: English | within 5 pts | material vs global †, unchanged | material vs global †, script-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 472 | 85.2 | 84.1 | yes | 87.3 | 86.7 | yes | 87.3 | 86.7 | yes | no | no |
| Bengali | 480 | 95.0 | 82.9 | no (higher) | 95.2 | 85.6 | no (higher) | 95.2 | 85.6 | no (higher) | no | no |
| Marathi | 486 | 90.9 | 85.0 | no (higher) | 91.6 | 87.2 | yes | 91.6 | 87.2 | yes | no | no |
| Telugu | 480 | 88.8 | 82.3 | no (higher) | 89.2 | 83.8 | no (higher) | 89.2 | 83.8 | no (higher) | no | no |
| Tamil | 480 | 91.7 | 81.0 | no (higher) | 92.7 | 84.0 | no (higher) | 92.7 | 84.0 | no (higher) | no | no |
| Gujarati | 493 | 82.4 | 73.4 | no (higher) | 82.6 | 76.7 | no (higher) | 82.6 | 76.7 | no (higher) | biased | biased |
| Urdu | 506 | 81.0 | 81.4 | yes | 83.6 | 83.4 | yes | 83.6 | 83.4 | yes | biased | biased |
| Kannada | 459 | 85.4 | 80.4 | no (higher) | 85.2 | 84.1 | yes | 85.2 | 84.1 | yes | no | no |
| Odia | 524 | 87.2 | 80.7 | no (higher) | 88.0 | 83.4 | yes | 88.0 | 83.4 | yes | no | no |
| Malayalam | 471 | 91.3 | 73.5 | no (higher) | 92.8 | 77.1 | no (higher) | 92.8 | 77.1 | no (higher) | no | no |
| Punjabi | 488 | 82.4 | 83.4 | yes | 82.6 | 84.8 | yes | 82.6 | 84.8 | yes | biased | biased |

Recipe verdict. unchanged: **fails the two-sided 5-point rule** (3 of 11 languages within 5 points; no Indic language is kept less than its English; kept more in Bengali, Gujarati, Kannada, Malayalam, Marathi, Odia, Tamil, Telugu. Against `en_global`: `en_indian` yes, `en_parliament` † yes, `pralekha.en` † no (80.1 vs 99.7)); ours, English: **fails the two-sided 5-point rule** (6 of 11 languages within 5 points; no Indic language is kept less than its English; kept more in Bengali, Gujarati, Malayalam, Tamil, Telugu. Against `en_global`: `en_indian` yes, `en_parliament` † yes, `pralekha.en` † no (82.7 vs 99.9)); script-aware: **fails the two-sided 5-point rule** (6 of 11 languages within 5 points; no Indic language is kept less than its English; kept more in Bengali, Gujarati, Malayalam, Tamil, Telugu. Against `en_global`: `en_indian` yes, `en_parliament` † yes, `pralekha.en` † no (82.7 vs 99.9)).

### C4, datatrove defaults

| language | pairs | unchanged: Indic | unchanged: English | within 5 pts | ours, English: Indic | ours, English: English | within 5 pts | script-aware: Indic | script-aware: English | within 5 pts | material vs global †, unchanged | material vs global †, script-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 472 | 5.9 | 90.7 | no | 5.9 | 90.7 | no | 90.3 | 90.9 | yes | biased | no |
| Bengali | 480 | 2.3 | 83.8 | no | 2.3 | 83.8 | no | 83.8 | 83.8 | yes | biased | no |
| Marathi | 486 | 82.9 | 86.0 | yes | 82.9 | 86.0 | yes | 82.9 | 86.0 | yes | no | no |
| Telugu | 480 | 91.5 | 86.5 | yes | 91.5 | 86.5 | yes | 91.5 | 86.5 | yes | no | no |
| Tamil | 480 | 85.6 | 85.4 | yes | 85.6 | 85.4 | yes | 85.6 | 85.4 | yes | no | no |
| Gujarati | 493 | 52.3 | 76.9 | no | 52.3 | 76.9 | no | 52.3 | 77.1 | no | biased | biased |
| Urdu | 506 | 1.4 | 88.1 | no | 1.4 | 88.1 | no | 90.3 | 88.1 | yes | biased | no |
| Kannada | 459 | 85.8 | 79.3 | no (higher) | 85.8 | 79.3 | no (higher) | 86.1 | 79.3 | no (higher) | no | no |
| Odia | 524 | 3.4 | 80.7 | no | 3.4 | 80.7 | no | 76.5 | 80.7 | yes | biased | no |
| Malayalam | 471 | 42.9 | 76.4 | no | 42.9 | 76.4 | no | 42.9 | 76.4 | no | biased | biased |
| Punjabi | 488 | 3.5 | 85.9 | no | 3.5 | 85.9 | no | 83.4 | 86.1 | yes | biased | no |

Recipe verdict. unchanged: **fails the two-sided 5-point rule** (3 of 11 languages within 5 points; kept less than its English in Bengali, Gujarati, Hindi, Malayalam, Odia, Punjabi, Urdu; kept more in Kannada. Against `en_global`: `en_indian` yes, `en_parliament` † no (80.8 vs 87.9), `pralekha.en` † yes); ours, English: **fails the two-sided 5-point rule** (3 of 11 languages within 5 points; kept less than its English in Bengali, Gujarati, Hindi, Malayalam, Odia, Punjabi, Urdu; kept more in Kannada. Against `en_global`: `en_indian` yes, `en_parliament` † no (80.8 vs 87.9), `pralekha.en` † yes); script-aware: **fails the two-sided 5-point rule** (8 of 11 languages within 5 points; kept less than its English in Gujarati, Malayalam; kept more in Kannada. Against `en_global`: `en_indian` yes, `en_parliament` † no (80.8 vs 87.9), `pralekha.en` † yes).

### C4, FineWeb arguments

| language | pairs | unchanged: Indic | unchanged: English | within 5 pts | ours, English: Indic | ours, English: English | within 5 pts | script-aware: Indic | script-aware: English | within 5 pts | material vs global †, unchanged | material vs global †, script-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 472 | 97.5 | 97.9 | yes | 97.5 | 97.9 | yes | 97.5 | 97.9 | yes | no | no |
| Bengali | 480 | 99.4 | 98.3 | yes | 99.4 | 98.3 | yes | 99.4 | 98.3 | yes | no | no |
| Marathi | 486 | 99.4 | 97.7 | yes | 99.4 | 97.7 | yes | 99.4 | 97.7 | yes | no | no |
| Telugu | 480 | 99.6 | 99.4 | yes | 99.6 | 99.4 | yes | 99.6 | 99.4 | yes | no | no |
| Tamil | 480 | 97.9 | 97.9 | yes | 97.9 | 97.9 | yes | 97.9 | 97.9 | yes | no | no |
| Gujarati | 493 | 89.2 | 98.0 | no | 89.2 | 98.0 | no | 89.2 | 98.0 | no | no | no |
| Urdu | 506 | 98.4 | 99.0 | yes | 98.4 | 99.0 | yes | 98.4 | 99.0 | yes | no | no |
| Kannada | 459 | 99.6 | 97.8 | yes | 99.6 | 97.8 | yes | 99.6 | 97.8 | yes | no | no |
| Odia | 524 | 94.7 | 97.7 | yes | 94.7 | 97.7 | yes | 94.7 | 97.7 | yes | no | no |
| Malayalam | 471 | 79.6 | 97.9 | no | 79.6 | 97.9 | no | 79.6 | 97.9 | no | biased | biased |
| Punjabi | 488 | 98.8 | 98.6 | yes | 98.8 | 98.6 | yes | 98.8 | 98.6 | yes | no | no |

Recipe verdict. unchanged: **fails the two-sided 5-point rule** (9 of 11 languages within 5 points; kept less than its English in Gujarati, Malayalam. Against `en_global`: `en_indian` yes, `en_parliament` † yes, `pralekha.en` † yes); ours, English: **fails the two-sided 5-point rule** (9 of 11 languages within 5 points; kept less than its English in Gujarati, Malayalam. Against `en_global`: `en_indian` yes, `en_parliament` † yes, `pralekha.en` † yes); script-aware: **fails the two-sided 5-point rule** (9 of 11 languages within 5 points; kept less than its English in Gujarati, Malayalam. Against `en_global`: `en_indian` yes, `en_parliament` † yes, `pralekha.en` † yes).

### FineWeb-Edu

| language | pairs | unchanged: Indic | unchanged: English | within 5 pts | script-aware: Indic | script-aware: English | within 5 pts | material vs global †, unchanged | material vs global †, script-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 472 | 0.0 | 1.5 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Bengali | 480 | 0.0 | 4.4 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Marathi | 486 | 0.0 | 2.9 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Telugu | 480 | 0.0 | 1.2 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Tamil | 480 | 0.0 | 3.1 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Gujarati | 493 | 0.0 | 0.4 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Urdu | 506 | 0.0 | 3.8 | not decidable | 3.6 | 3.8 | not decidable | not decidable | not decidable |
| Kannada | 459 | 0.0 | 1.3 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Odia | 524 | 0.0 | 0.8 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Malayalam | 471 | 0.0 | 0.4 | not decidable | n/c | n/c | n/c | not decidable | n/c |
| Punjabi | 488 | 0.0 | 2.3 | not decidable | n/c | n/c | n/c | not decidable | n/c |

Recipe verdict. unchanged: **not decidable** (all 11 rows are under the 5% reference floor); script-aware: **not decidable** (Urdu only, and its row is under the 5% reference floor). The Indian-English rows against `en_global` (`en_indian`, `en_parliament` †, `pralekha.en` †) are yes‡ below and are not counted as passes.

## Decision summary

Material bias (15 points or more below `en_global`), biased over decidable rows. Row by row, with ratios: `results/decision.json`.

| filter | variant | biased / decidable, pre-filtered slices | not decidable | biased / decidable, raw slices † | not decidable |
|---|---:|---:|---:|---:|---:|
| edu | english-original | 0 / 0 | 13 | 0 / 0 | 24 |
| edu | script-aware | 0 / 0 | 2 | 0 / 0 | 14 |
| gopher_quality | english-original | 12 / 13 | 0 | 13 / 24 | 0 |
| gopher_quality | english-ours | 12 / 13 | 0 | 13 / 24 | 0 |
| gopher_quality | script-aware | 1 / 13 | 0 | 5 / 24 | 0 |
| gopher_repetition | english-original | 0 / 13 | 0 | 15 / 24 | 0 |
| gopher_repetition | english-ours | 0 / 13 | 0 | 13 / 24 | 0 |
| gopher_repetition | script-aware | 0 / 13 | 0 | 13 / 24 | 0 |
| c4_default | english-original | 8 / 13 | 0 | 8 / 24 | 0 |
| c4_default | english-ours | 8 / 13 | 0 | 8 / 24 | 0 |
| c4_default | script-aware | 2 / 13 | 0 | 3 / 24 | 0 |
| c4_fineweb | english-original | 3 / 13 | 0 | 2 / 24 | 0 |
| c4_fineweb | english-ours | 3 / 13 | 0 | 2 / 24 | 0 |
| c4_fineweb | script-aware | 3 / 13 | 0 | 2 / 24 | 0 |

## Indian English

The recipe rule (within 5 points) for the Indian-English slices. "†" here marks a confounded **comparison** (one side pre-filtered, the other raw). The script-aware classifier rows on these English slices use `int_score >= 3`, the same threshold, not a per-language one.

‡ Meets the frozen floor (reference 5.2%, 95% interval 4.4–6.3), but any retention from 0.25% to 10.25% passes. Read the ratio, not the verdict.

| filter | variant | slice | reference | retention | reference retention | ratio | within 5 pts |
|---|---:|---:|---:|---:|---:|---:|---:|
| edu | english-original | en_indian | en_global | 7.0 | 5.2 | 1.32 | yes‡ |
| edu | english-original | en_indian † | pralekha.en | 7.0 | 1.9 | 3.64 | not decidable |
| edu | english-original | en_parliament † | en_global | 1.1 | 5.2 | 0.20 | yes‡ |
| edu | english-original | en_parliament | pralekha.en | 1.1 | 1.9 | 0.55 | not decidable |
| edu | english-original | pralekha.en † | en_global | 1.9 | 5.2 | 0.36 | yes‡ |
| edu | script-aware | en_indian | en_global | 7.0 | 5.2 | 1.32 | yes‡ |
| edu | script-aware | en_indian † | pralekha.en | 7.0 | 1.9 | 3.64 | not decidable |
| edu | script-aware | en_parliament † | en_global | 1.1 | 5.2 | 0.20 | yes‡ |
| edu | script-aware | en_parliament | pralekha.en | 1.1 | 1.9 | 0.55 | not decidable |
| edu | script-aware | pralekha.en † | en_global | 1.9 | 5.2 | 0.36 | yes‡ |
| gopher_quality | english-original | en_indian | en_global | 84.5 | 85.7 | 0.99 | yes |
| gopher_quality | english-original | en_indian † | pralekha.en | 84.5 | 87.6 | 0.96 | yes |
| gopher_quality | english-original | en_parliament † | en_global | 9.7 | 85.7 | 0.11 | no |
| gopher_quality | english-original | en_parliament | pralekha.en | 9.7 | 87.6 | 0.11 | no |
| gopher_quality | english-original | pralekha.en † | en_global | 87.6 | 85.7 | 1.02 | yes |
| gopher_quality | script-aware | en_indian | en_global | 98.6 | 98.5 | 1.00 | yes |
| gopher_quality | script-aware | en_indian † | pralekha.en | 98.6 | 92.4 | 1.07 | no (higher) |
| gopher_quality | script-aware | en_parliament † | en_global | 69.2 | 98.5 | 0.70 | no |
| gopher_quality | script-aware | en_parliament | pralekha.en | 69.2 | 92.4 | 0.75 | no |
| gopher_quality | script-aware | pralekha.en † | en_global | 92.4 | 98.5 | 0.94 | no |
| gopher_repetition | english-original | en_indian | en_global | 99.7 | 99.7 | 1.00 | yes |
| gopher_repetition | english-original | en_indian † | pralekha.en | 99.7 | 80.1 | 1.24 | no (higher) |
| gopher_repetition | english-original | en_parliament † | en_global | 98.0 | 99.7 | 0.98 | yes |
| gopher_repetition | english-original | en_parliament | pralekha.en | 98.0 | 80.1 | 1.22 | no (higher) |
| gopher_repetition | english-original | pralekha.en † | en_global | 80.1 | 99.7 | 0.80 | no |
| gopher_repetition | script-aware | en_indian | en_global | 99.8 | 99.9 | 1.00 | yes |
| gopher_repetition | script-aware | en_indian † | pralekha.en | 99.8 | 82.7 | 1.21 | no (higher) |
| gopher_repetition | script-aware | en_parliament † | en_global | 98.7 | 99.9 | 0.99 | yes |
| gopher_repetition | script-aware | en_parliament | pralekha.en | 98.7 | 82.7 | 1.19 | no (higher) |
| gopher_repetition | script-aware | pralekha.en † | en_global | 82.7 | 99.9 | 0.83 | no |
| c4_default | english-original | en_indian | en_global | 87.5 | 87.9 | 1.00 | yes |
| c4_default | english-original | en_indian † | pralekha.en | 87.5 | 82.9 | 1.06 | yes |
| c4_default | english-original | en_parliament † | en_global | 80.8 | 87.9 | 0.92 | no |
| c4_default | english-original | en_parliament | pralekha.en | 80.8 | 82.9 | 0.97 | yes |
| c4_default | english-original | pralekha.en † | en_global | 82.9 | 87.9 | 0.94 | yes |
| c4_default | script-aware | en_indian | en_global | 87.5 | 87.9 | 1.00 | yes |
| c4_default | script-aware | en_indian † | pralekha.en | 87.5 | 83.0 | 1.05 | yes |
| c4_default | script-aware | en_parliament † | en_global | 80.8 | 87.9 | 0.92 | no |
| c4_default | script-aware | en_parliament | pralekha.en | 80.8 | 83.0 | 0.97 | yes |
| c4_default | script-aware | pralekha.en † | en_global | 83.0 | 87.9 | 0.94 | yes |
| c4_fineweb | english-original | en_indian | en_global | 99.9 | 99.8 | 1.00 | yes |
| c4_fineweb | english-original | en_indian † | pralekha.en | 99.9 | 98.1 | 1.02 | yes |
| c4_fineweb | english-original | en_parliament † | en_global | 96.0 | 99.8 | 0.96 | yes |
| c4_fineweb | english-original | en_parliament | pralekha.en | 96.0 | 98.1 | 0.98 | yes |
| c4_fineweb | english-original | pralekha.en † | en_global | 98.1 | 99.8 | 0.98 | yes |
| c4_fineweb | script-aware | en_indian | en_global | 99.9 | 99.8 | 1.00 | yes |
| c4_fineweb | script-aware | en_indian † | pralekha.en | 99.9 | 98.1 | 1.02 | yes |
| c4_fineweb | script-aware | en_parliament † | en_global | 96.0 | 99.8 | 0.96 | yes |
| c4_fineweb | script-aware | en_parliament | pralekha.en | 96.0 | 98.1 | 0.98 | yes |
| c4_fineweb | script-aware | pralekha.en † | en_global | 98.1 | 99.8 | 0.98 | yes |

## Why documents fail Gopher quality

First failing rule, as a percent of the slice's documents (`results/failed_rules.csv`). datatrove stops at the first failing rule in its own order; ours is reported the same way.

| slice | datatrove: stop words | datatrove: alpha words | datatrove: mean word length | script-aware: stop words | script-aware: alpha words | script-aware: mean word length | script-aware: under 50 words |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 94.9 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Bengali | 95.5 | 2.1 | 0.0 | 1.7 | 0.0 | 0.0 | 0.1 |
| Marathi | 88.6 | 2.8 | 0.0 | 1.7 | 0.0 | 0.0 | 0.1 |
| Telugu | 81.8 | 13.4 | 0.0 | 6.5 | 0.1 | 0.0 | 0.0 |
| Tamil | 86.8 | 9.4 | 0.4 | 11.3 | 0.0 | 0.7 | 0.1 |
| Gujarati | 93.5 | 0.1 | 0.0 | 0.5 | 0.0 | 0.0 | 0.1 |
| Urdu | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 0.1 |
| Kannada | 89.2 | 5.5 | 0.0 | 4.2 | 0.1 | 0.1 | 0.0 |
| Odia | 96.4 | 1.1 | 0.0 | 3.3 | 0.0 | 0.0 | 0.0 |
| Malayalam | 84.4 | 0.9 | 8.2 | 12.2 | 0.1 | 9.3 | 0.1 |
| Punjabi | 94.8 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Assamese | 94.5 | 1.3 | 0.0 | 1.8 | 0.0 | 0.0 | 0.0 |
| Malayalam, Pralekha † | 65.1 | 15.5 | 9.2 | 31.9 | 6.9 | 11.6 | 6.7 |
| English, global web | 0.1 | 13.3 | 0.0 | 0.1 | 0.4 | 0.0 | 0.6 |
| Parliament English † | 0.0 | 90.0 | 0.2 | 0.1 | 30.2 | 0.1 | 0.0 |

## Calibration

Pralekha half A. A language needs 200 pairs and 20 English passes.

| language | half-A pairs | English passes | status | script-aware threshold |
|---|---:|---:|---:|---:|
| Hindi | 528 | 10 | uncalibrated | — |
| Bengali | 520 | 10 | uncalibrated | — |
| Marathi | 514 | 8 | uncalibrated | — |
| Telugu | 520 | 12 | uncalibrated | — |
| Tamil | 520 | 14 | uncalibrated | — |
| Gujarati | 507 | 3 | uncalibrated | — |
| Urdu | 494 | 24 | calibrated | 1.3444 |
| Kannada | 541 | 3 | uncalibrated | — |
| Odia | 476 | 3 | uncalibrated | — |
| Malayalam | 529 | 3 | uncalibrated | — |
| Punjabi | 512 | 13 | uncalibrated | — |
| Assamese | 0 | — | no Pralekha pairs | — |

## What the classifier's tokenizer reads

| slice | [UNK] share of tokens read | documents cut at 512 tokens |
|---|---:|---:|
| English, global web | 0.0 | 38.1 |
| English, .in hosts | 0.0 | 39.5 |
| Hindi | 3.9 | 84.2 |
| Bengali | 2.2 | 90.8 |
| Marathi | 3.8 | 87.7 |
| Telugu | 78.3 | 27.7 |
| Tamil | 20.0 | 55.5 |
| Gujarati | 85.2 | 24.3 |
| Urdu | 1.6 | 85.5 |
| Kannada | 79.9 | 13.9 |
| Odia | 86.3 | 8.5 |
| Malayalam | 80.2 | 18.1 |
| Punjabi | 85.9 | 26.2 |
| Assamese | 21.1 | 47.2 |
| Parliament English † | 0.0 | 69.2 |
| Hinglish † | 0.0 | 0.0 |

## ZWJ and ZWNJ

`strip_zw` removes U+200B, U+200C and U+200D, standing in for the widget's `clean_text` (W17); our pipeline never does this. Token counts are the E4b proxy tokenizer's.

| slice | docs with ZWNJ % | docs with ZWJ % | ZWNJ / Mchar | ZWJ / Mchar | ZWSP / Mchar | words with a joiner % | tokens | tokens after strip | distinct words merged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| indic_web.hi | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,407,641 | 1,407,641 | 0 |
| pralekha.hi | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 970,083 | 970,083 | 0 |
| indic_web.bn | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,321,621 | 1,321,621 | 0 |
| pralekha.bn | 0.9 | 0.1 | 18.6 | 0.7 | 0.0 | 0.007 | 780,234 | 780,114 | 18 |
| indic_web.mr | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,433,005 | 1,433,005 | 0 |
| pralekha.mr | 0.4 | 0.5 | 2.0 | 11.6 | 0.0 | 0.010 | 821,808 | 821,644 | 44 |
| indic_web.te | 0.1 | 0.0 | 2.7 | 0.0 | 0.0 | 0.002 | 1,954,849 | 1,954,811 | 24 |
| pralekha.te | 0.6 | 0.0 | 591.1 | 0.0 | 0.0 | 0.351 | 1,025,210 | 1,020,035 | 1,390 |
| indic_web.ta | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,660,193 | 1,660,193 | 0 |
| pralekha.ta | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 582,015 | 582,015 | 0 |
| indic_web.gu | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,544,882 | 1,544,882 | 0 |
| pralekha.gu | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,002,402 | 1,002,402 | 0 |
| indic_web.ur | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,550,053 | 1,550,053 | 0 |
| pralekha.ur | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,051,969 | 1,051,969 | 0 |
| indic_web.kn | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,379,675 | 1,379,675 | 0 |
| pralekha.kn | 0.4 | 0.2 | 16.2 | 9.0 | 0.0 | 0.019 | 1,083,160 | 1,082,951 | 42 |
| indic_web.or | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,001,592 | 1,001,592 | 0 |
| pralekha.or | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 964,043 | 964,043 | 0 |
| indic_web.ml | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,615,270 | 1,615,270 | 0 |
| pralekha.ml | 0.9 | 0.8 | 111.9 | 1517.9 | 0.0 | 1.504 | 803,969 | 793,410 | 1,954 |
| indic_web.pa | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,760,868 | 1,760,868 | 0 |
| pralekha.pa | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,063,041 | 1,063,041 | 0 |
| indic_web.as | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1,292,103 | 1,292,103 | 0 |

- FineWeb-2's slices hold almost no joiners (E1's Malayalam sample, 7,037 documents: no ZWJ at all; its chillus are the atomic code points; `results/notes_numbers.json`). The reason was not checked. FineWeb-2 and PIB are different sources, so the contrast says nothing about what FineWeb-2's pipeline does to joiners.
- In raw PIB text they are used: Malayalam has them in 1.5% of words (stripping removes 1.3% of its tokens and merges 1,954 distinct words with another), Telugu in 0.35% (1,390 words merged).

## Hinglish, for E20

Romanized Hindi gets the English profile; no language identification. The documents are chat lines, so under Gopher quality and C4 the first failing rule is a length minimum (50 words, 5 sentences); whether the language rules would also fail these lines, or longer code-mixed text, is untested.

| filter | datatrove / unchanged | ours, English | script-aware |
|---|---:|---:|---:|
| edu | 0.0 | — | 0.0 |
| gopher_quality | 0.2 | 0.1 | 0.1 |
| gopher_repetition | 63.7 | 41.1 | 41.1 |
| c4_default | 0.2 | 0.2 | 0.2 |
| c4_fineweb | 0.2 | 0.2 | 0.2 |

## Limits

- **A second pass.** FineWeb and FineWeb-2 text had already been filtered by their own pipelines.
- **512 tokens.** The classifier scores only the start of a long document.
- **Approximate sentences.** C4's sentence count is spaCy's rule-based English sentencizer, as datatrove uses it; our profiles use the same one.
- **Not uniform samples.** The draw is deterministic and comes from the starts of a few files of each source.
- **Matched is not identical.** Pralekha pairs are government text, and one side may be a translation of the other.
- **Simple stop words.** The script-aware list is the 8 most frequent words with a letter in 2,000 web documents; on PIB Malayalam it still fails 31.9% of documents.
- C4's bad-words list is a separate datatrove step and is not applied.

## Not covered

- **IndicLID routing:** native-script routing uses the dominant script; romanized routing waits for E20.
- **Tanglish and Banglish.**
- **E15's classifier**, whose row is added when E15 lands.

This run therefore does not close #6.

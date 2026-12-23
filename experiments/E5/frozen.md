E5 operational definitions, frozen before the run (the rules are this issue's and the spec's).

- **Same threshold:** each filter's own default. FineWeb-Edu keeps `int_score >= 3`; the Gopher and C4 heuristics apply all their rules at datatrove 0.11.0's defaults. C4 also runs with the arguments of datatrove's FineWeb example (`filter_no_terminal_punct=False`).
- **Variants:** `english-original` (datatrove 0.11.0 itself), `english-ours` (our re-implementation with the English profile: a tokenizer check) and `script-aware`. They are reported side by side; differences between the first two are tokenizer effects.
- **Script-aware heuristics:** stop words are the 8 most frequent words with a letter in `stopwords.<lang>`, documents that are in no scored slice. Sentence ends include the danda and the Arabic marks; letters and marks count as alphabetic. A Latin-script document gets the English profile.
- **Script-aware classifier:** per-language score thresholds from `calibrate_thresholds` on Pralekha half A, so that the Indic side keeps the share its English side keeps at `int_score >= 3`. A language needs 200 half-A pairs and 20 English passes; otherwise it is uncalibrated and has no script-aware classifier row. English and romanized text keep `int_score >= 3` (not calibrated). Assamese has no Pralekha pairs.
- **Matched quality:** Pralekha pairs (the same PIB document in English and in the Indic language). Thresholds are calibrated on half A and reported on half B.
- **Retention:** the share of documents kept. The share of characters kept is reported beside it.
- **Material bias:** retention 15 points or more below `en_global` (the FineWeb sample), same filter and variant. Decided only if the `en_global` retention is at least 15%.
- **Recipe acceptable:** retention within 5 points of the English reference at matched quality. Decided only if the reference retention is above 5%.
- **Undecidable rows** are reported as "not decidable", never as pass or fail.
- **Source filtering:** `en_global`, `en_indian` and the Indic web slices already passed FineWeb's or FineWeb-2's filters; Pralekha, parliament and Hinglish text is raw. A comparison across that line is confounded and is marked as such.
- **Indian English:** `en_indian` is FineWeb pages whose URL host is `in` or ends in `.in` (served from Indian domains, not proof of Indian authorship); `en_parliament` is Lok Sabha questions and answers.
- **Not covered by this run:** IndicLID routing (native-script routing uses the dominant script; romanized routing waits for E20), Tanglish and Banglish, and E15's classifier, whose row is added when E15 lands. This run does not close the issue.

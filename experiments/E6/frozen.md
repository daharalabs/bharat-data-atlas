E6 rules, frozen before batch E6-1 (the text for issue #7; `python -m bda.proxy.e6` applies them).

- **Question:** which sources earn their place? Each arm is B0's mix with all four lanes × 0.9 and one source at 0.10 of the tokens (lane `e6.<source>`); `indic` stays the exact lane. Arms swap tokens, not words.
- **Arms and target slices** (`arms.yaml`):
  - `indic_mean`: sangraha-verified, sangraha-synthetic, indiccorp-v2, madlad-400, hplt-3, nemotron-indic-specialized, wikipedia, pralekha, pmindia, wikisource-indic.
  - `india_knowledge`: sansad-debates, lok-sabha-qa, supreme-court-judgments.
  - `en_indian`: indian-english-slice.
  - Not run: Project Madurai and NPTEL (not cleared). An arm whose source cannot fill its lane is `supply_limited` and not run.
- **Runs:** 100M tokens each, seeds 1234 and 1235 for every arm. Seed 1236 for the top 5 runs only while cut 4 stays held (re-checked after every batch). An arm's label uses every seed it shares with B0 (the `seeds` column says how many).
- **Baseline and δ:** B0's three seeds. δ = max(0.005 bpb, 2 × B0's seed SD) per row, from `experiments/B0/results/delta.json` (sha256 `af9a2813ac3eb884bcae6ea93445603818408b2b0f1106ca44362f0c9f7f88de`).
- **Verdict of a row:** `better` if the 95% CI of the paired bootstrap over documents (B = 10,000, bootstrap seed 0) is below 0 and −delta_mean > δ; `worse` if it is above 0 and delta_mean > δ; else `no difference`.
- **The rule:** an arm earns its place if its target row is `better` and no other row of the veto is `worse`. The veto is every per-slice row except `agentic_json`, and `indic_mean`. `agentic_json` and `pooled` do not veto: `agentic_json`'s documents share tool schemas, so its interval is too narrow, and `pooled` includes it. Both are reported beside every arm. A source that hurts only these two passes.
- **Labels:** `earns`; `earns except agentic_json (flagged)` (it earns its place, and `agentic_json` is `worse`); `trade-off` (target `better`, a veto row `worse`); `no gain` (target not `better`, no veto row `worse`); `harms` (target not `better`, a veto row or the target `worse`).
- **Top 5:** the five arms with the lowest target delta_mean, ties by `pooled` delta_mean, from seeds 1234 and 1235 only, before any third seed runs.
- **Words delivered:** per arm, the tokens drawn from each pack of its lane (`composition.jsonl`) × that pack's words per token (`pools.json`), the mean over seeds. Words per token differ between arms under one tokenizer, and are reported.
- **Curves:** bpb at steps 4,272, 5,188 and the last, on the first 100 documents of each eval slice; logged, not part of the rule.
- This replaces the issue's older "B0 seed range" rule with the spec's δ rule, and its "92M proxy" with 58.5M.

## Amended 26 Dec 2026, after the E6-1 pilot and before any other arm ran: verdicts against a dilution control

The text above is as posted on issue #7 before E6-1 and is not changed; where this section differs, it applies (ruling R-M4-18, the owner's yes, 26 Dec 2026).

- **Why.** The pilot, `E6-sangraha-verified` against B0 over seeds 1234 and 1235 (`measured`): `indic_mean` −0.0537 bpb and `pooled` −0.0384, but `code`, `en_global`, `en_indian` and `math` worse by 0.007 to 0.015. Every arm takes 10% of B0's English, code and math tokens, so those slices are expected to get worse by more than δ (one pilot arm; `indian-english-slice` adds English itself), and nearly every arm would be labelled `trade-off`.
- **The control.** `E6-control-fineweb2`: B0's four lanes × 0.9 and a lane `e6.control-fineweb2` at 0.10 of more FineWeb-2 Indic text (B0's source, revision and alpha 0.3 language shares), drawn anew, without any document B0 trains or is scored on or that E5 held out. It runs seeds 1234 and 1235, and seed 1236 if any arm gets a third seed while cut 4 is held.
- **Verdicts.** Each source arm's rows, verdicts, label and place in the top 5 are against the control's runs, paired by document and by seed. The rest of the rule stands: δ (from B0's seeds), the bootstrap, the veto rows (`agentic_json` and `pooled` do not veto), the labels and the top 5.
- **The control's noise.** All arms are compared with the same control runs, so the control's own seed noise shifts every arm together and is not measured separately; δ (2 × B0's seed SD, at least 0.005 bpb) is the seed-noise guard.
- **B0.** Each arm is still compared with B0, and that comparison and the label it would give are reported beside (the columns `b0_*`).
- **The control itself** is reported against B0, the cost of the dilution. It is never labelled or ranked, and is not in the top 5.
- Without a control run of every seed an arm ran, the analysis labels nothing.

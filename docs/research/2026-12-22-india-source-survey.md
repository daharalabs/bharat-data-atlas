<!-- Research note compiled 22 Dec 2026; numbers marked as published/measured/estimate inside. Verify † items before quoting. -->

# India-first data source survey (probed 22 Dec 2026)

This was read-only: no files written or changed, no access requests, and no benchmark or IndicSafe downloads. I read only READMEs, listings and metadata. The system switched on plan mode late in the run; I wrote no plan file.

**Number marks:** `P[n]` = published (link n at the bottom). `M` = measured by me. `C` = my arithmetic on published numbers.
**Stage codes:** PT pretrain, MID mid-train/anneal, SFT, PREF preference, RL verifiable RL, EVAL evaluation only.
**Gated:** "auto" = click-through terms; "denied" = the HF account in use has not accepted them.

## Findings that change the plan

1. **Indic headline totals are mostly synthetic.** Sangraha is 251.3B tokens, of which 162.7B (about 65%) is synthetic. Verified is 64.3B P[1], but that includes 12.8B English, so verified Indic is about 51.5B (C).
2. **Newer than the class material:**
   - NVIDIA's synthetic Indic sets (about 2,156B and 296B tokens).
   - A Parliament corpus completed 16 Dec 2026.
   - AI4Bharat's translated benchmark suite (23 Nov 2026). It makes an evaluation firewall necessary.
3. **I found no human-written Indian preference dataset.** My HF searches found only small machine-derived "hindi dpo" sets. That gap is a good original contribution.
4. **Licences rule out several obvious choices.** Samanantar and XL-Sum are non-commercial. NCERT, AIR news, Rekhta and Bharatavani are restricted.

## The India-perspective ask, in the instructor's words

The transcript is speech-to-text, so the errors are as recorded. File: `course:session-03/transcript.txt`.

| Line | Exact words |
|---|---|
| 476 | "I somehow want you to think about how do you train a model that thinks from India perspective first" |
| 477 | "how do you train a model that has the Indian at least Asian pers perspective, right?" |
| 478 | "Where is your alignment going to come from? Where is your preference going to come from? ... What benchmark can you use for Indian perspective?" |
| 450 | "the culture, the history, everything that India stands for or whatever is captured is in some other English language is also there but it's kept in those languages" |
| 452 | "it's not just that we don't have the data set we do not have our point of view data set" |
| 368 | "How do we talk about politics? How do we speak to a boss or our employee or a driver or a kid?" |
| 453 | "Kindly do the needful and revert back" ... "please prepone the meeting. It is too much hectic ... that is how people do speak." |
| 508 | "every single historical impedent that has happened in India tipan was there in mess he fought the battle all of his documents if we can talk about Shakespeare why can't we talk about tulias" |
| 497 | "the Indian government needs to decide to create this data set and release it like what we've done in medicine" |
| 340 | "RBI will have triions of documents, Trillions of tokens and documents Same goes for bank, same goes for other agencies" |
| 443 | "our indic data sets are locked inside banks inside the kata BBMP and the government agencies" |
| 687 | "I was hoping the NCRT and Indian books will help but they are crap literally they are not scannable or even usable" |
| 281 | "being able to recite the constitution of India in Tamil" |

- **Lesson:** `lesson.md` §8 (line 148) calls for "native collection, language-aware filtering, and explicit protection during training".
- **Flashcard:** `flashcards.md` Q2 gives the best India-first grounding source as "Primary or official Indian sources with provenance". Q6 says to hold unclear-rights sources.

## Table 1. Course-named Indic and India corpora

| Source | Course (where) | HF id / URL | Licence | Gated | Human / synthetic | Stages | Risk |
|---|---|---|---|---|---|---|---|
| Sangraha | tr 446-457, 525; lesson §8; widgets 5, 6, 10, 11, 14 | `ai4bharat/sangraha`, parquet, 286.3M rows P[1] | CC-BY-4.0 | no | verified, unverified and synthetic are separate configs | PT, MID | Synthetic is translated English Wikimedia; verified includes OCR and speech transcripts |
| IndicCorp v2 | tr 67, 261, 525; widgets 6, 11, 22 | `ai4bharat/IndicCorpV2`, raw .txt, 20.9B tokens P[2] | CC0 in card text; no HF tag | no | human web/news | PT | News copyright under the CC0 label; three Hindi files have identical sizes (M), check for duplicates |
| FineWeb-2 (FineWeb family) | tr 320, 446, 457, 547; widgets 11, 14 | `HuggingFaceFW/fineweb-2` | ODC-By 1.0 + Common Crawl terms | no | human web | PT | No English; language-ID errors possible |
| MADLAD-400 | tr 446, 526; widgets 11, 15 | `allenai/MADLAD-400` | ODC-By | no | human web; clean and noisy | PT | Crawl ends Aug 2022; noisy split has a detached-virama bug |
| CulturaX | tr 446, 527; widget 11 | `uonlp/CulturaX` | mC4 + OSCAR terms | auto, denied | human web | PT | Older; overlaps mC4 and OSCAR |
| IndicTrans2 MT corpus (about 90B) | widget 11 | exact repo not identified | unknown | unknown | machine-translated | PT | Translationese |
| IndicXlit romanised (about 72B) | widget 11 | exact repo not identified | unknown | unknown | transliterated | PT | Not native writing |
| Wikipedia | tr 39, 457, 577-611, 756; widget 14 | `wikimedia/wikipedia` 20231101; `omarkamali/wikipedia-monthly` | CC-BY-SA + GFDL | no | human | PT, MID | Share-alike (tr 457); benchmark leakage |

### Per-language sizes (units differ by column)

| Lang | Sangraha verified / synthetic (M tok) P[1] | FineWeb-2 (M words) P[3] | MADLAD clean (B chars) P[4] | CulturaX (B tok) P[5] | HPLT 3.0 (B tok) P[6] | Nemotron-CC synthetic (B tok) P[7] | IndicCorp v2 raw (GB) M | Wikipedia parquet (MB) M |
|---|---|---|---|---|---|---|---|---|
| hi | 12617 / 9579 | 11174 | 20.1 | 16.8 | 26.77 | 120.9 | 3×26.66 | 237.8 |
| bn | 10604 / 13814 | 6154 | 4.3 | 9.6 | 16.36 | 113.3 | 15.99 | 343.9 |
| ta | 3985 / 11859 | 1937 | 10.6 | 4.4 | unknown | 127.8 | 11.79 | 265.7 |
| te | 3707 / 11925 | 891 | 5.1 | 1.57 | unknown | 156.1 | 15.76 | 215.1 |
| mr | 2827 / 10817 | 1541 | 5.5 | 1.96 | 4.68 | 124.1 | 14.55 | 82.0 |
| ur | 3658 / 9416 | 2733 | 2.7 | 2.70 | unknown | 137.4 | 5.59 | 167.6 |
| gu | 3648 / 12935 | 934 | 2.1 | 1.13 | unknown | 159.9 | 14.13 | 39.6 |
| kn | 1778 / 12087 | 749 | 2.2 | 1.24 | unknown | 147.8 | 19.58 | 147.2 |
| ml | 2731 / 13130 | 1054 | 6.3 | 2.10 | 6.64 | 153.3 | 26.32 | 183.1 |
| pa | 1075 / 9970 | 523 | 0.80 | 0.73 | 2.32 | 217.9 | 9.48 | 81.5 |
| or | 1177 / 11338 | 334 | 0.31 | 0.10 | 1.54 | 266.9 | 2.18 | 26.7 |
| as | 292 / 11696 | unknown | 0.18 | 0.08 | unknown | 27.8 | 1.18 | 34.6 |
| ne | 1823 / 10589 | 1643 | unknown | unknown | unknown | 140.8 | 14.77 | unknown |
| sa | 1329 / 13554 | unknown | unknown | unknown | unknown | 19.5 | 3.11 | 23.9 |

- **Sangraha unverified (M tok), P[1]:** hi 12348, bn 5609, ta 1516, ur 1328, te 647, mr 652, gu 597.
- **Sangraha smaller languages, verified (M tok), P[1]:** mai 14.6, gom 10.1, mni 7.4, brx 1.5, kas 0.5, sat 0.3, doi 0.06.

## Table 2. Course-named India source types

| Source | Where | Access | Licence / gated | Human | Stages | Risk |
|---|---|---|---|---|---|---|
| NCERT textbooks | tr 443-444, 509, 687 | ncert.nic.in PDFs, layout-heavy; many unofficial HF uploads | Copyrighted; June 2026 advisory against unauthorised copying P[22], which does not mention AI training | human | hold | Rights; extraction quality |
| Banks, RBI, BBMP, agencies | tr 340, 443 | mostly not public | unknown | human | RBI public circulars: PT | Not accessible; personal data |
| Constitution of India | tr 281 | indiacode.nic.in; also likely inside the Parliament and legal sets | reuse terms not confirmed | human | PT, MID, RL (fact lookup) | Translation quality |
| Times of India and news | tr 49, 458; widget 14 | scrape | publisher copyright; `ai4bharat` news is inside IndicCorp | human | avoid direct scraping | Litigation risk; see legal note |
| Books, historical documents (Tipu Sultan, Tulsidas) | tr 508-509 | Wikisource, DLI (Tables 5) | public domain only | human | PT | OCR quality |
| Vedas, epics, oral tradition | tr 490-508 (a student raises it) | Sanskrit Wikisource | varies by edition | human | PT | Instructor calls it small: "Maximum million million tokens. That's not where the information is" |
| Scraped news, book torrents, forum dumps | tr 458; widget 14 | n/a | unclear or infringing | n/a | exclude | Named as warnings |

## Table 3. Course-named global sources (not India-specific)

| Source | Where | HF id | Licence | Gated | Human / synthetic | Stages | Note |
|---|---|---|---|---|---|---|---|
| Common Crawl head/middle/tail | tr 66-67; widgets 9, 22 | commoncrawl.org | CC terms of use | no | human | PT | Raw; needs the full cleaning pipeline |
| Reddit | tr 66-67; widget 22 | not probed | platform terms | unknown | human | hold | Rights |
| RefinedWeb | tr 67 | `tiiuae/falcon-refinedweb`, 968M rows P | ODC-By | no | human | PT | English |
| CC-News | tr 67 | `vblagoje/cc_news` | "unknown" | no | human | hold | Licence unknown |
| DCLM, FineWeb-Edu | tr 320, 432, 457, 547 | `mlfoundations/dclm-baseline-1.0`; `HuggingFaceFW/fineweb-edu` | CC-BY-4.0; ODC-By | no | human | PT, MID | English |
| Nemotron-CC | tr 432; widgets 2, 5, 7, 10 | `nvidia/Nemotron-CC-v2`, `-v2.1` | NVIDIA terms | manual | human + synthetic | PT | Gate |
| StarCoder, The Stack v2 | tr 68, 607; widgets 1, 6, 14, 20, 22 | `bigcode/the-stack-v2(-dedup)`; `bigcode/starcoderdata` | per-repo / "other" | auto, denied for Stack v2 | human | PT | Licence filtering |
| peS2o, arXiv, proof-pile-2 | tr 68; widget 22 | `allenai/peS2o` (about 40M papers P); `EleutherAI/proof-pile-2` (55B tok P) | ODC-By; none declared | no | human | PT | Per-paper rights |
| OpenWebMath, FineMath | widget 6 | `open-web-math/open-web-math` (6.3M docs P); `HuggingFaceTB/finemath` | ODC-By | no | human | PT, MID | English |
| Dolmino mix (synth math) | tr 320; widgets 1, 12 | `allenai/dolmino-mix-1124` | ODC-By | no | mixed | MID | Check for benchmark leakage |
| finephrase | widgets 16, 22 | `HuggingFaceFW/finephrase` | ODC-By | no | synthetic | MID | Synthetic |
| flan_v2 | tr 68; widgets 16, 22 | `Muennighoff/flan` (mirror) | none declared | no | mixed | MID, SFT | Contains benchmark-train tasks |
| NuminaMath | tr 689; widgets 16, 22 | `AI-MO/NuminaMath-CoT` (859,494 rows P) | Apache-2.0 | no | human problems, model solutions | SFT, RL | Contest overlap with AIME |
| GSM8K | tr 321 | `openai/gsm8k` | MIT | no | human | RL (train split) | Keep test split sealed |
| Code unit tests: CodeContests, TACO, APPS | tr 321; widget 1 | `deepmind/code_contests`; `BAAI/TACO`; `codeparrot/apps` | CC-BY-4.0; Apache-2.0; MIT | no | human | RL | Contamination; weak tests |
| OpenCodeReasoning-2, Ling-Coder | widget 1 | `nvidia/OpenCodeReasoning-2`; `inclusionAI/Ling-Coder-SFT`, `-DPO` | CC-BY-4.0; Apache-2.0 | no | synthetic | SFT, PREF | Teacher-model terms |
| MathCoder2, CodeFeedback, Self-OSS-Instruct | widget 1 | MathCoder2 repo not found; `m-a-p/Code-Feedback`; `ise-uiuc/Magicoder-OSS-Instruct-75K` | unknown; Apache-2.0; MIT | no | synthetic | SFT | Teacher-model terms |
| SmolTalk2, Tulu-3, OpenHermes, ShareGPT | tr 320; widget 1 (ShareGPT marked weak) | `HuggingFaceTB/smoltalk2`; `allenai/tulu-3-sft-mixture`; `teknium/OpenHermes-2.5` | none declared; ODC-By; none declared | no | mostly synthetic | SFT | GPT-4 distillation |
| UltraFeedback, HelpSteer3, Skywork | tr 320; widget 1 | `openbmb/UltraFeedback`; `nvidia/HelpSteer3`; `Skywork/Skywork-Reward-Preference-80K-v0.2` | MIT; CC-BY-4.0; none declared | no | HelpSteer3 human-rated; others mostly model-rated | PREF | No Indic in HelpSteer3 |
| Claude API traces (distillation) | tr 312-313 | n/a | provider terms likely prohibit (not verified) | n/a | synthetic | avoid | Terms of service |

The course also names `code_tab` and `code_crlf` (tr 68). I could not identify them as public datasets.

## Table 4. Added: Indic web, synthetic and parallel data

| Source | HF id / URL | Size | Licence | Gated | Human / synthetic | Stages | Risk |
|---|---|---|---|---|---|---|---|
| HPLT 3.0 | download from data.hplt-project.org, not HF | table above P[6] | CC0 on packaging only | no | human web | PT | Does not own the text |
| GlotCC V1 | `cis-lmu/GlotCC-V1` | unknown | CC0 | no | human web | PT | Small for Indic |
| Indian-English slice | derive from FineWeb or DCLM by URL (.in domains) | unknown; to be measured | inherits ODC-By / CC-BY | no | human | PT, MID | A .in filter is only a proxy |
| Nemotron Indic CC v1 | `nvidia/Nemotron-Pretraining-Indic-CC-v1` | 1.93B rows, about 2,156B tok, about 8.65 TiB P[7] | NVIDIA data agreement + source terms | manual, denied | synthetic translation | PT | Training-only terms |
| Nemotron Indic Specialized v1 | `nvidia/Nemotron-Pretraining-Indic-Specialized-v1` | 168M rows, 295.8B tok, about 1.14 TiB; hi 21.2B, bn 20.2B, ta 22.4B, te 25.4B P[8] | CC-BY-4.0 mostly; parts CC-BY-SA/GFDL | no | synthetic (Gemma 4 31B and others) | PT, MID | Translationese; Gemma-derived |
| Samanantar | `ai4bharat/samanantar` | rows: hi 10.1M, bn 8.6M, ml 5.9M P | CC-BY-NC-4.0 | no | human parallel + mined | PT (research only) | Non-commercial |
| BPCC | `ai4bharat/BPCC` | 22 languages; size not read | not read | auto | mixed | PT | Licence unread |
| Pralekha | `ai4bharat/Pralekha` | about 3.95 GB; hi 204,809 docs P | CC-BY-4.0 | no | human, document-aligned | PT, SFT (translation) | Origin looks like PIB (unverified) |
| Aksharantar | `ai4bharat/Aksharantar` | 26M pairs, 21 languages P | "cc" (variant unspecified) | no | human + mined | tokenizer, SFT | Word pairs only |

## Table 5. Added: government, legal, libraries, education, speech

| Source | HF id / URL | Size | Licence | Access | Human / synthetic | Stages | Risk |
|---|---|---|---|---|---|---|---|
| Sansad debates (OpenIndica) | `bebhuvan/sansad-debates` | 396,226 docs, 8.5M pages, 5.49 GB, en+hi, 1854-2026 P[9] | CC0 claimed | open parquet | human text, VLM re-transcription | PT, MID | Single maintainer; spot-check OCR; political balance |
| Lok Sabha Q&A | `opensansad/lok-sabha-qa` | 150,808 rows, 2015-2026 P[11] | CC-BY-4.0 | open | human | PT, SFT (question-answer) | Government-side answers |
| OpenIndica gazetteers, censuses, commissions | `bebhuvan/openindica` | 269,478 pages, 512.9 MB, 1880-1965 P[10] | CC0 claimed | open | human, OCR | PT, capped | Colonial viewpoint; downweight |
| Supreme Court judgments | [AWS open data, repo](https://github.com/vanga/indian-supreme-court-judgments) | about 35K, 52.24 GB P[12] | CC-BY-4.0 | S3, PDF | human | PT, RL (citation lookup) | PDF extraction; personal data |
| High Court judgments | [repo](https://github.com/vanga/indian-high-court-judgments) | about 19.4M, 1.43 TiB P[13] | CC-BY-4.0 | S3, PDF | human | PT (sample) | Procedural boilerplate; personal data |
| KanoonGPT case laws, legal documents | `KanoonGPT/indian-case-laws`, `indian-legal-documents` | 35,851 acts and rules P | Apache-2.0 declared | open | human | PT | Licence declared by scraper |
| InJudgements | `opennyaiorg/InJudgements_dataset` | unknown | not read | denied | human | PT | Gate |
| Indian Kanoon | api.indiankanoon.org; unofficial HF scrapes | unknown | terms not confirmed | paid API | human | hold | Prefer the AWS sets |
| PIB releases | pib.gov.in; no substantial HF set found | unknown | free reproduction with accuracy and credit; third-party material excluded P[20] | scrape; homepage returned 403 to my fetcher | human | PT, MID, SFT | Government viewpoint |
| CVIT-PIB parallel | paper P[31] | 407K pairs, 10 language pairs | not stated | download | mined | PT | Licence unknown |
| Mann ki Baat | `ai4bharat/Mann-ki-Baat` | unknown | not read | auto, denied | human | PT | One speaker |
| PMIndia | data.statmt.org/pmindia | up to 56,000 sentences per pair, 13 languages P[18] | CC-BY-4.0 | download | human | PT | Small; government viewpoint |
| eGazette, India Code | egazette.gov.in, indiacode.nic.in | unknown | Gazette matter and judgments are exempt under s.52(1)(q), except Acts without commentary (secondary source P[28]) | PDF | human | PT | Legacy Indic fonts |
| data.gov.in | [GODL-India](https://data.gov.in/government-open-data-license-india) | mostly tabular | GODL, commercial allowed P[29] | API | human | SFT/RL (tool use over tables) | Little prose |
| AIKosh | aikosh.indiaai.gov.in | over 15,000 datasets P[19] | per dataset | some need contributor approval | mixed | catalogue | Check each item |
| AIR / newsonair | newsonair.gov.in | unknown | personal, non-commercial use only P[21] | scrape | human | exclude | Rights |
| Internet Archive Public Library of India | archive.org `digitallibraryindia` | 578,533 items M: en 271,564; sa 54,412; hi 53,177; bn 37,065; ur 32,734; te 18,221; ta 5,768; mr 4,238 | mixed, per item | scans, OCR needed | human | PT (public-domain subset) | Rights and OCR unverified |
| Servants of Knowledge | archive.org | 91,931 items M | per item | scans | human | PT | Same |
| Wikisource Indic | `wikimedia/wikisource`; live wikis | article counts M: gu 66,799; ta 40,713; bn 39,567; te 26,774; ml 20,878; sa 20,469; hi 6,047; mr 4,793; as 4,593; pa 3,267; kn 1,560; or 1,319 | CC-BY-SA; texts often public domain | use fresh dumps | human | PT | HF dump looks broken for bn (12 KB) and hi (443 KB) M |
| Project Madurai | projectmadurai.org; unofficial HF mirrors | unknown | redistribution allowed with header intact; asks to be contacted before online distribution P[24] | HTML/PDF | human | PT | Tamil classics only |
| Rekhta | rekhta.org | unknown | copyrighted | web | human | exclude | Rights |
| Bharatavani | bharatavani.in | unknown | educational only, no derivatives P[25] | web | human | exclude | Rights |
| Sahitya Akademi | sahitya-akademi.gov.in | unknown | not verified | web | human | hold | Rights |
| DIKSHA / NROER | diksha.gov.in | unknown | per item; CC BY 4.0 among permitted licences P[23]; some NC variants | portal | human | PT, MID | Check every item's licence |
| NPTEL | `ai4bharat/NPTEL`; [Shiksha](https://arxiv.org/abs/2412.09025) | Shiksha: 2.8M pairs, 8 languages P[30] | AI4Bharat page listed CC-BY-4.0; Shiksha not read | auto | human translation | PT, MID (STEM) | NPTEL site terms unverified |
| IndicVoices, Shrutilipi, Spoken-Tutorial | `ai4bharat/*` | unknown | not read | auto, denied | human speech transcripts | PT (colloquial register) | Gate; short utterances |

## Table 6. Added: code and agentic (India)

I found no Indian agentic-trace corpus. Repo sizes and licences below are from the GitHub API (M).

| Source | URL | Licence | Human | Stages | Risk |
|---|---|---|---|---|---|
| DIGIT (egovernments, 138 repos) | github.com/egovernments | MIT (DIGIT-OSS, Digit-Core) | human | PT, seed for agent tasks | Mostly Java/JS |
| Sunbird (project-sunbird 88, Sunbird-Ed 64 repos) | github.com/Sunbird-Ed | MIT (SunbirdEd-portal, sunbird-rc-core) | human | PT | Same |
| MOSIP (107 repos) | github.com/mosip | MPL-2.0 (registration) | human | PT | File-level copyleft |
| ONDC (150 repos) | github.com/ONDC-Official | none, or not a recognised licence | human specs | seed only; hold | Unclear rights |
| Beckn specs | github.com/beckn/protocol-specifications | not a recognised SPDX licence | human | seed only | Read the licence file |
| Sahamati account aggregator | github.com/Sahamati | Apache-2.0 | human | agent tool schemas | Tiny |
| API Setu OpenAPI specs | apisetu.gov.in | unverified | human | SFT/RL (mock tool calls) | Terms unverified |
| UPI / NPCI spec | not found public | n/a | n/a | exclude | Use public circulars only |
| Hindi-English function calling | `miraiminds/function-calling-dataset-Hindi-english` | none declared | unknown | hold | Provenance unknown |

## Table 7. Added: SFT, preference and safety

| Source | HF id | Size | Licence | Gated | Human / synthetic | Stages | Risk |
|---|---|---|---|---|---|---|---|
| Aya dataset | `CohereLabs/aya_dataset` | 202,362 train rows, all languages P[16] | Apache-2.0 | no | human-written | SFT | Indic share is small |
| Aya collection | `CohereLabs/aya_collection_language_split` | not read | not read | no | templated and translated | SFT | Translationese |
| Aya red-teaming | `CohereLabs/aya_redteaming` | includes Hindi | Apache-2.0 | no | human | PREF, EVAL | Keep part held out |
| IndicAlign | `ai4bharat/indic-align` | e.g. HH-RLHF-T 32.6k, Toxic-Matrix 90.3k P[15] | CC-BY-4.0 | no | translated + Llama 2 synthetic | SFT, safety | Llama 2 output terms |
| Airavata instruct data | `ai4bharat/indic-instruct-data-v0.1` | flan_v2 67,463; dolly 15,011; anudesh 7,577 P | per source, not read | no | mostly translated | SFT | en+hi only |
| Samvaad | `sarvamai/samvaad-hi-v1` | 101,476 conversations P[17] | Apache-2.0 | no | likely synthetic | SFT | en, hi, Hinglish only |
| Bhasha-SFT, Bhasha-Wiki | `soketlabs/*` | not read | mixed; wiki CC-BY-SA-3.0 | no | aggregated, translated | SFT | Duplicates of the above |
| Nemotron Personas India | `nvidia/Nemotron-Personas-India` | 1M each en_IN, hi Devanagari, hi Latin P | CC-BY-4.0 | no | synthetic, census-grounded | seed for SFT/PREF | Stereotype risk |
| Hinglish Everyday Conversations | `Abhishekcr448/Hinglish-Everyday-Conversations-1M` | about 1M | MIT | no | likely synthetic | SFT, capped | Repetitive |
| Hindi DPO sets | e.g. `aaditya/orca_dpo_pairs-Hindi` | small | not read | no | translated | PREF baseline | Not Indian perspective |
| IndicSafe-type sets | `ppattnay/IndicSafe`, `CobuildX-AI/IndicSafetyDetX`, `anna-sarvam/indic-safety-eval`, `r1-b/indic-safety` | unknown (listing only, not opened) | not read | some auto/manual | unknown | EVAL | Deliberately not downloaded |
| Indic-Bias | `ai4bharat/Indic-Bias` | unknown | not read | auto, denied | unknown | EVAL | Gate |

## Table 8. Evaluation only (never train on these)

| Source | HF id | Licence | Gated | Note |
|---|---|---|---|---|
| MILU / MILU-1.5 | `ai4bharat/MILU`, `MILU-1.5` | CC-BY-4.0 | auto / no | 11 languages, 41 subjects; closest "Indian knowledge" benchmark |
| BhashaBench | `bharatgenai/BhashaBench-{Multi,Legal,Finance,Krishi,Ayur}` | Multi CC-BY-4.0; others not read | Multi no; others auto | Indian domain knowledge |
| IndicGenBench | `google/IndicGenBench_*` | not read | no | Generation tasks; course grep found no mention |
| IndicIFEval | `ai4bharat/IndicIFEval` | CC-BY-4.0 | no | Instruction following |
| Indic MMLU-Pro, GSM8K | `ai4bharat/indic-mmlu-pro`, `indic-gsm8k` | MIT; Apache-2.0 | no | Translated, dated 23 Nov 2026 |
| Indic SWE-bench, HumanEval, MBPP, AIME and others | `ai4bharat/indic-*` | SWE-bench: Apache-2.0 (14 languages); others not read | some gated | Translated issues; code and tests unchanged |
| Sarvam eval sets | `sarvamai/mmlu-indic`, `gsm8k-indic`, etc. | not read | no | Translated |
| FLORES+ | `openlanguagedata/flores_plus` | CC-BY-SA-4.0 | auto | Use for the fertility table |
| Belebele | `facebook/belebele` | CC-BY-SA-4.0 | no | Reading comprehension |
| SangrahaTox | `LingoIITGN/SangrahaTox` | research only, "other" | not read | Cultural toxicity, image + text |
| Golden proxy sets from the course | MMLU, Math500, GSM8K, MILU, HumanEval, MBPP, AIME, GPQA (widget 22) | various | various | Decontaminate all training data against these and their Indic translations |

## Ten sources that matter most for an "India-first" claim

1. **Sangraha verified:** the largest verified Indic source I found; open and CC-BY-4.0.
2. **Sansad debates:** India arguing about itself, in primary sources, back to the colonial period.
3. **Supreme Court and High Court judgments:** primary, dated and citable Indian reasoning.
4. **PIB releases:** the official position in multiple languages. Label it as the government's view and balance it.
5. **FineWeb-2 Indic:** recent human web text with a clear licence.
6. **A measured Indian-English slice:** covers "Kindly do the needful" registers that English quality filters drop. It has to be built.
7. **Public-domain Wikisource and DLI texts:** the history and literature the instructor asked for.
8. **DIKSHA and state-board items marked CC BY:** the school-level material that NCERT can't legally supply.
9. **Aya Indic:** human-written instructions, not translations.
10. **MILU-1.5 (evaluation):** without an India-specific test, the claim can't be checked.

The course asks where Indian preferences will come from (tr 478), and none of these supplies them. A small, hand-written and reviewed Indian preference set would be needed.

## Legal context worth stating in the write-up

- **ANI v. OpenAI (Delhi High Court, 24 July 2026):** an interim injunction was refused, on a prima facie fair-dealing view. The main suit is still pending [26].
- **DPIIT working paper (8 Dec 2025):** proposes a mandatory paid blanket licence for AI training. I found no later enactment [27].

## Could not verify

- **Licence or terms not confirmed:** Sahitya Akademi, Rekhta's exact copying clause, ePathshala, NPTEL site, MEA speeches, India Code and eGazette portal terms, Indian Kanoon scraping and prices, API Setu, NCERT's official licence page (secondary sources conflict).
- **Not probed:** Bhashini/ULCA, LDC-IL, Vistaar, Reddit access.
- **Not found on HF:** a substantial PIB set, an AIR set, a Digital Library of India text set, National Digital Library data, ONDC or UPI tool-calling data. My searches were short queries, so this is not proof of absence.
- **Exact repo unidentified:** the IndicTrans2 and IndicXlit corpora in widget 11, MathCoder2, `code_tab`/`code_crlf`, the "74 GitHub repos" set in widget 10.
- **Unknown sizes:** HPLT 3.0 for ta, te, kn, gu, as and ur; FineWeb-2 Assamese.
- **Needs the user:** accepting HF terms for CulturaX, Mann-ki-Baat, IndicVoices, Shrutilipi, Indic-Bias, InJudgements, The Stack v2 and Nemotron Indic CC.

## Source links

1. [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha)
2. [IndicCorp v2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2)
3. [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
4. [MADLAD-400 paper, Table 9](https://arxiv.org/abs/2309.04662)
5. [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX)
6. [HPLT 3.0](https://hplt-project.org/datasets/v3.0)
7. [Nemotron Indic CC](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-CC-v1)
8. [Nemotron Indic Specialized](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-Specialized-v1)
9. [Sansad debates](https://huggingface.co/datasets/bebhuvan/sansad-debates)
10. [OpenIndica](https://huggingface.co/datasets/bebhuvan/openindica)
11. [Lok Sabha Q&A](https://huggingface.co/datasets/opensansad/lok-sabha-qa)
12. [Supreme Court data](https://github.com/vanga/indian-supreme-court-judgments)
13. [High Court data](https://github.com/vanga/indian-high-court-judgments)
15. [IndicAlign](https://huggingface.co/datasets/ai4bharat/indic-align)
16. [Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset)
17. [Samvaad](https://huggingface.co/datasets/sarvamai/samvaad-hi-v1)
18. [PMIndia paper](https://arxiv.org/abs/2001.09907)
19. [PIB release on AIKosh](https://pib.gov.in/PressReleasePage.aspx?PRID=2301666)
20. [PIB copyright policy](https://pib.gov.in/Content/102_2_Copyright-Policy.aspx) (read through search excerpts)
21. [Newsonair copyright policy](https://www.newsonair.gov.in/copyright-policy) (search excerpts)
22. [NCERT advisory](https://newsonair.gov.in/the-ncert-issues-advisory-warning-against-copyright-infringement)
23. [DIKSHA FAQ](https://www.diksha.gov.in/help/faqs/user/) (search excerpts)
24. [Project Madurai FAQ](https://projectmadurai.org/faq.html)
25. [Bharatavani policy](https://bharatavani.in/ho/cop_pol)
26. [ANI v. OpenAI judgment](https://www.scobserver.in/wp-content/uploads/2026/08/DHC-OpenAI-v-ANI-Judgement.pdf)
27. [DPIIT proposal summary](https://intellectual-property-helpdesk.ec.europa.eu/news-events/news/one-nation-one-licence-artificial-intelligence-copyright-licensing-2025-12-10_en)
28. [PRS on s.52(1)(q)](https://prsindia.org/theprsblog/are-laws-covered-by-copyright)
29. [GODL-India](https://data.gov.in/government-open-data-license-india) (search excerpts)
30. [Shiksha paper](https://arxiv.org/abs/2412.09025)
31. [CVIT-PIB paper](https://preview.aclanthology.org/moar-dois/2020.lrec-1.462.pdf)
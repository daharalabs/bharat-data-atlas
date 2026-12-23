<!-- Research note compiled 22 Dec 2026: coverage of every Session 3 concept (lesson, full transcript, flashcards, widgets) against the plan. T = transcript line, L = lesson line, W = widget. -->

**Bottom line:** the plan is strong on Indic fertility, filter bias, source value, provenance and India-perspective scoring. It is weak or empty on:
- the coding, agentic and math half of the brief;
- several course mechanisms it says it "implements and tests" but has no experiment for (always-on channel, anneal reserve, two-stage classifier, golden-proxy selector);
- synthetic-data method, extraction cleaning, repetition, the math-mining loop and release licence.

**What I read:** transcript lines 1–775 end to end, `lesson.md`, flashcards, assignment, the widget-numbers note, the plan, and the visible text of most widgets. I did not check published figures against their papers. I changed no project or course file; I only wrote a small HTML-to-text script in the scratchpad.

E11 is not in the spec file yet. Rows marked E11 count it as planned.

**Key:** T = `transcript.txt` line. L = `lesson.md` line. W# = widget. FC = flashcard. Q = coverage: F full, P partial, M missing.

## Coverage matrix

### A. Framing, training stages, data format

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|1|Data is the model|L15; T5-8|Architectures converged; the corpus makes the difference|R|F||
|2|Money sets the data amount|T15-21|Scaling laws turn budget into model size and tokens|R|P|Add a 40B cost line (tokens, GPU-hours)|
|3|Five stages, each with its own unit and loss|L45-53; T14-15, 307-321; W1|Document, then reserve, pair, chosen/rejected, prompt+verifier|R|P|Per-stage table: unit, loss, format, volume|
|4|Volume falls ~10⁶, noise tolerance inverts|L53; W1|Quality needs rise as volume falls|R|P|Same table|
|5|Mid-training quality bar|T307-311, 655-657|News-anchor, documentary, research-paper language|R|P|Define an anneal quality bar, including Indic|
|6|SFT loss excludes the instruction|T312; FC7|Instruction-response; loss on response only|R, E9|P|State the format and mask|
|7|SFT needs only 100K–1M; collect own chats|T319; W1|"Record our own discussion"|E9|P|Add consented-logs route|
|8|Reasoning tags enter at SFT|T716-723; L140|Give reasoning data from SFT on|none|M|R section; reasoning share of SFT|
|9|Qwen3-style staging: general, reasoning, long-context|W4|30T, then ~5T, then hundreds of B|none|M|Add reasoning and long-context pools to R|
|10|Preference data adds bias; a human must judge|T313-316, 361-368|Human sits and says what is not right|E9|P|Human-written subset (gap 9)|
|11|Region-dependent norms and answers|T313|India and US answers and terms differ|E8|P|IPI norms domain|
|12|Politically sensitive questions|T314, 319|Do not let a model be baited on parties|E8 ("balanced")|P|Even-handedness items|
|13|Adversarial users and safety|T319-320|People break models and publish it|none|M|India-specific red-team set and safety data|
|14|RL data: long rollouts, end reward|T316-321, 393-401; W1|10–100K prompts, long agent trajectories|R (RLVR), E3|P|List RL sources and how obtained|
|15|Faulty verifier teaches wrong behaviour|L53; T688-689; W1|Math graders, code unit tests|none|M|Verifier false-pass audit|
|16|Data format; JSON is tokenized as text|T536-546|JSON is needed for coding|E3|P|State formats per stage|
|17|4096-token packing, padding, chunk boundaries|T39, 610-618|Pretraining cuts need not end on a sentence|none|M|One packing line in R|
|18|Shards, caching, ~1M-token batch|T32-42, 122-139|400M-token shards moved from S3|manifests|P|Minor; note shard spec|
|19|Mix domains in a batch|T36-37, 231-234|V4 random; "some mind" is needed|none|M|Arm: random vs source-grouped batches|
|20|The budget is words, not tokens|T45-46, 577-588|~1.33 tokens per word; words constrain|E2-E4, R|P|Size the recipe in words and tokens|

### B. V4 corpus, mixture, selection, growth

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|21|Three tiers: pools, always-on, golden proxy|L33-37; T47; W22|Operational split of 1,118B tokens|R|P|Put tiers in the recipe|
|22|Always-on 8% Indic|T62-64, 251-252; L164|Like speaking the home language abroad|none (B0 has Indic 15%)|M|Ablate (gap 4)|
|23|8% is an unproven hunch|T73-83|No paper, no ablation run|none|M|Same: a clean original result|
|24|Always-on also carries benchmark *train* splits|W16, W22; L226|Format familiarity is allowed|R firewall|P|State train-split policy|
|25|Always-on Indic in SFT too|T344-345|Instructor answered yes|none|M|Fixed Indic share in SFT and preference mixes|
|26|OPUS selector: keeps ~40%, ~6× effective, costly|T68-72, 195-206|Model is asked whether it will learn|none|M|Mini-selector arm or explicit exclusion|
|27|Only the model itself can judge learnability|T220-224|Another model's verdict will not correlate|none|M|Discuss; bears on proxy transfer|
|28|Golden proxy steers selection, never trains|T282-284; L37|A test the selector optimizes toward|E8 private split (firewall only)|P|Gap 10|
|29|English-heavy proxy undervalues Indic (cosine 0.876)|W15, W22|OPUS would reject Indic|E5 (filter only)|P|Measure selector bias, not only filter bias|
|30|Mixture shifts by growth stage|T48-51, 171-178; W22|Web 42→6%, code 13→35%, STEM 7→39%|R (training phases only)|M|Schedule arm (gap 13)|
|31|Mixture set by intuition, checked by validation|T86-89, 182-184|Watch per-domain curves rise|E6|P|Report validation curves by slice|
|32|Keep breadth while specializing|T239-240|Lawyer must still know Bangalore traffic|E6 B0|F||
|33|Seeded growth 1B→3B→8B→120B, ~10× saving|T9-10, 64-65, 110|Smaller model initializes the larger|none|M|R: decide whether 40B is grown|
|34|One tokenizer across seeded stages|T90-95|Embedding weights cannot change|none|M|R: freeze tokenizer before stage 1|
|35|New generations train from scratch; new tokenizer means scratch|T208-214, 712-715|Data changed, so retrain|none|M|One line in R|
|36|No sample repeated across stages|T217-219|V4 had surplus data|none|M|Fold into repetition ledger|
|37|Web pools: CC head/middle/tail, Reddit, RefinedWeb, CC-News|T66-68; W22|D1 foundation, D2 diverse|E1|P|Cards exist; no arm needed|
|38|Indian public sets are rough|T67, 459|"As good as Bangalore roads"|E1, E6|F||

### C. Scale and supply

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|39|Frontier budgets 30–36T, 119 languages|L19; T12-13; W4|V5 might focus on ~20|R|P|Timeline figure|
|40|Chinchilla 20 tokens/param, training loss only|T321-330, 681-683; W2|40B gives 800B (class said "200B", T475)|R|F||
|41|Target ~100–150 tokens/param|T332-334|Instructor's own target; small models go higher|R uses 250–375|P|See contradiction 1|
|42|V5 hunch 10–30T|T338; L81; W4|Depends on how much data is built|R|F||
|43|Over-training buys cheaper inference|L65; W2|Smaller model, more tokens|R|P|Justify the ratio with this|
|44|Loss targets; no mathematical floor|T65, 681-685|V4 ~1.5–1.6; frontier below 1|none|M|Minor|
|45|Repetition: ~4 epochs free, 16 wasted|T336-337; L73-77; W3|Instructor: 2–3 is the safe max|none|M|Gap 8|
|46|Unique, trained and effective tokens differ|T72, 370-375; W22|"Trained on 15T" means trained|R|M|Supply ledger|
|47|Data wall ~300T, 2026–2032|L83-89; T338-339; W5|Projection with wide uncertainty|none|P|One paragraph in R|
|48|Escapes: synthetic, multilingual, licensed|T339; W5|Licensed deals move the wall|E1, E6, E11|P|Add licensed or partnership route|
|49|Locked institutional data|T340, 443|RBI, banks, BBMP, agencies|none|M|"Locked, needs policy" rows in atlas|

### D. Which data buys which capability

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|50|Work back from benchmarks to data|L93; T340-341; W6|Mix and match by target|R|P|Capability-to-source table|
|51|Code lifts non-code skills (+8.2, +4.2, +6.6%)|T427-428; L101; W20|Code is logic|none|M|Code-share arm|
|52|Too much code hurts|L101; W20|Syntax and factual tasks drop|none|M|Same arm, high share|
|53|DeepSeekMath mining loop (120B, 51.7% MATH)|T429; L105-107; W20|Seed, classifier, mine, repeat; also works for a language|none|M|Gap 5|
|54|Repair a weak domain by continued training|T429-430|Crawl that domain instead of retraining|none|M|Branch from B0 checkpoint|
|55|Math needs LaTeX/markdown tokens|T562-567|Else the same message costs many tokens|E3|P|Also put it in tokenizer training mix|
|56|Coding needs STEM; math is everywhere|T290, 644-649|Cross-domain capability|E6 slices|P|Report cross-slice effects|
|57|Code sources: permissive, with tests and docs|T68; L95; FC4; W1|Stack v2, StarCoder, CodeTab|E1|P|Code arms and execution filter|
|58|Cross-source code dedup (~20% overlap)|T605-607|Consolidate Stack v2 and StarCoder|E7 (web only)|M|Measure overlap on samples|
|59|STEM sources: peS2o, arXiv, Proof-Pile|T68; W22|STEM pool|E1, E3|P|STEM English arm|
|60|Native, parallel and domain-diverse Indic|L95|Tokenizer must not waste budget|E6|P|Add a parallel-text arm|
|61|Specific books build specific skills|T22-27|Irodov, Morrison-Boyd|none|M|Fold into OCR probe|
|62|Make benchmarks for new domains as tasks|T384-392|"Open Gmail" browser task|E8|P|Small India agent tasks (gap 1)|
|63|One general model over narrow ones|T639-652|Every domain is cross-domain|implicit|F||

### E. Quality filtering and classifiers

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|64|Quality beats quantity|L109-117; T430-432; W7|DCLM 57→64; Nemotron +5.6 MMLU|E7|P|Add raw vs filtered at equal budget|
|65|Two-stage: LLM labels, then cheap classifier|L119-126; T433-434; W8|0–5 labels, fastText|E5 uses an existing one|M|Build one (gap 3)|
|66|Topic/domain router classifier|T433-434|Is it science, math, Hindi?|none|M|Same build, second head|
|67|Classifier labels start with humans|T483-489|"Someone has to work somewhere"|none|M|Hand-label a few hundred|
|68|Which classifier is open research|T691-693|Secret sauce; part of assignment|none|M|Report what was compared|
|69|Threshold is a sourcing decision|T435-436; W8|Tokens dropped against quality|E5|P|Sweep thresholds per language|
|70|Test the classifier's coverage and failures|L128|It is part of the recipe|E5|P|Error analysis per language|
|71|Junk types to reject|T435-436|Category pages, keyword stuffing, boilerplate|E1|P|Fixtures for each type|
|72|English-tuned filters delete Indic|L158-162; W15|Real V4 failure mode|E5|F||
|73|Indian English is legitimate|T453; W15|"Do the needful", "prepone"|E5, E8|F||
|74|Code-mixed and Hinglish text|L158; W8|Filters penalise it|none|M|Gap 11|
|75|Script-aware filter plus protection|T455; L162|Fix for filter erasure|E5, E7|F||
|76|Detached-virama encoding bug|W11, W15|Broken Brahmic clusters look like garbage|none|M|Script-integrity audit|
|77|General vs domain-specific quality filter|T547-548|Both exist|none|M|Note in classifier section|
|78|Manual review is impossible at scale|T300-301|Needs automated audit|E1|F||
|79|Measure "no new information"|T403-404; W22|Entropy, repetition per band|E1 (dup, perplexity)|P|Add entropy and repetition rate|

### F. Deduplication and extraction

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|80|Dedup removes repeats, leakage, over-representation|L132; T437|Required hygiene|E1, E7|F||
|81|Per-snapshot beats global|T437-441; L134-138; W9|Global drops ~58% and hurts|E7|P|100M-token proxy may not reproduce it; report what was removed|
|82|No rule for removing time- or topic-bound junk|T549-552|Instructor: no solution|none|M|List as open question|
|83|Naive strip vs good or browser-based extraction|L188-196; T458-459; W17|Same page, very different text|none (trafilatura listed)|M|Gap 6|
|84|Control characters and ghost chat tags|W17; L192|V4 leaked `[USER]`, `<\|endoftext\|>`|none|M|Audit every sample|
|85|Garbage-token rate as a metric|T459; W17, W22|Code band 7.98%, B2 9.14%|none|M|Add to source cards|

### G. Synthetic data

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|86|Synthetic data must be explored properly|T425; L140|A headline takeaway|E11|P|Write E11 into the spec|
|87|Rephrasing (Nemotron-CC pattern)|T442; L144; W10|Rewrite what exists|E11|F||
|88|Q&A, textbook, exercise, explanation styles|T442-443; L140; W10|Four styles from one Telugu seed|E11|P|Make style a factor|
|89|Translation in both directions|T382-383, 442-443; W11|IndicTrans2 MT in Sangraha|E6, E11|F||
|90|Transliteration as synthetic (~72B)|W11|IndicXlit in Sangraha|none|M|E1 flag; ties to gap 11|
|91|Verifiable synthetic code, math, reasoning|L140; T425|Checkable outputs|none|M|E11 arm with execution check|
|92|Synthesis to cover unseen tokens|W10, W1|74 repos for 758 unseen tokens|E4 (seen ≥N)|P|Zero-occurrence token report|
|93|Teacher, prompt, verification, diversity, seed quality|L146|What synthetic value depends on|E11|P|Make each a controlled factor|
|94|Real/synthetic share curve, ~30–50%|T445-446; L144; W10|Quality falls past that|E11 (not stated)|P|Sweep shares (gap 2)|
|95|Model collapse and seed amplification limit|L144; W10|One seed cannot be stretched forever|E11 (diversity)|P|Variants-per-seed sweep|
|96|Nemotron-CC: 4.4T real + 1.9T synthetic|W7, W10|+5.6 MMLU over DCLM at 1T|E11, R|P|Cite as the anchor|
|97|Headline multilingual counts are inflated|L152-156; T447-450; W11|Telugu 16.3B → 3.7B verified|E1|F||
|98|Translationese quality varies|T450|"Sometimes good sometimes bad"|E1, E7|F||
|99|Knowledge sits in Indian languages; translation needs less data|T272-281, 450|Translating is not knowing|E6, MILU, IPI|P|State the hypothesis: native vs translated on India slices|
|100|Distilling frontier APIs: "gold" data, terms issue|T312-313, 319, 397|Chinese rivals accused of extracting|E9 uses Gemma|P|Teacher-licence policy for E9 and E11|
|101|Non-text synthetic reasoning data|T568-573|Student idea; allowed|none|M|Optional mention|

### H. Indic and India-specific sources

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|102|Pick languages by speaker population; V4 had 11|T263, 479-480|Top 10 spoken|E2 (12)|P|Show the selection table and per-language token shares|
|103|Indic too scarce to split by domain|T259-263|Science and politics not separated|E6 STEM arm|P|Route Indic by domain, report gaps|
|104|FineWeb-2 is often Bible/Wikipedia|W11|70% of language-script pairs draw most docs there|E1|P|Add source-concentration metric|
|105|Oral tradition, epics and variants, audio|T490-508|Should speech be used?|E1 heritage|P|R section on audio/ASR transcripts|
|106|Vedas are small (~1M tokens); history is elsewhere|T508|Histories, letters, poets|none|M|Count tokens to test the claim|
|107|NCERT and Indian books unscannable; OCR|T443-445, 508-509, 687|Image-heavy, not machine-readable|none (NCERT red)|M|OCR probe (gap 15)|
|108|Government must release as a national priority|T493-499|Like medicine|R|M|Policy paragraph|
|109|Official primary sources ground India facts|FC2|With provenance|E6|F||

### I. Provenance, licence, openness

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|110|Provenance questions and source registry|L168-172; FC3|Origin, transforms, rights|E1|F||
|111|Capture provenance at collection, per shard|L186; W14|Cannot be rebuilt later|manifests|F||
|112|Unknown rights: hold; one red poisons the blend|FC6; W14; T458|Safest default|licence rules|F||
|113|Obligations combine (share-alike, non-commercial)|T457; L180|Wikipedia blocks an MIT release|licence rules|P|Show blend obligations|
|114|Claimed licences are often wrong|W14|Audit found 3/7 mislabeled|E1|P|"Claimed vs checked" column|
|115|Grey zone: buying or scanning books|T501-503, 458|The line "is always gray"|excluded|P|State and justify the stance|
|116|Openness choice; release data; share-back licence|T27-28, 456-457; L174; W13|Where do we want to sit?|none|M|R decision on model and data release|
|117|EU AI Act training-content summary|W13, W14|Per-source disclosure duty|none|M|One line; the registry can generate it|

### J. Evaluation and integrity

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|118|Hard train/eval wall, immutable held-out|L59, 218-228; FC5|A trained test item is no longer a test|E8, firewall|F||
|119|Leaks via blogs, solution repos, synthetic, SFT sets|L222; T29-31|Explained answers leak|E1 (13-gram)|P|Run contamination on synthetic and SFT sets|
|120|Fuzzy and semantic contamination checks|L228|Beyond exact match|E1 (n-gram only)|P|Add embedding near-match|
|121|Canary and answer-completion probes|T465-469; W16|If it completes the answer, it saw it|IPI canary|P|Probe open models and proxies|
|122|Drop bands above a leakage level (18.7%)|W16, W22|B2 was cut|E1 measures|P|Set a threshold in advance|
|123|Pick ~10 benchmarks; evaluation is costly|T426-427|Cannot run a thousand|none|M|10-benchmark scorecard|
|124|Beat Gemma 4 on MMLU, LiveCodeBench, GPQA, HLE, others|T340-343, 475-476|"I need to be better than gamma"|named as the bar only|M|Gap 1|
|125|Agentic benchmarks: Agents' Last Exam, browser tasks|T388-392, 555-561|Target them and their vocabulary|E3 (tokens only)|M|Gap 1|
|126|Gemma's Indic performance|T476|Find the published numbers|findings, E8|F||
|127|Benchmark for Indian perspective|T478|Open question|E8 IPI|F||
|128|Validate per language and domain during training|T88-89, 154-170, 176|Detects forgetting|proxy slices|F||
|129|Eval suite scales with model size; subsets ≥5%|T695-711|No coding tests on tiny models|MILU subsets|P|State subset rule per stage|
|130|Public benchmarks can be cheated|T31-32, 631-637|Weak models still get caught|IPI private split|F||
|131|Cheap proxy before scale; proxy predicts full run|L206-216; T463-465; W19|Rank, then scale the winner|E6, E7|P|No transfer check (gap 7)|
|132|Every data decision is an ablation|L216|Else it is an opinion|E6, E7|P|Tag each recipe line measured or assumed|

### K. Anneal and curriculum

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|133|Anneal reserve planned at collection, ~15–25% of the run|L198-204; T460-463, 655-657; W12|Save the best for last|R only|M|Gap 12|
|134|Anneal mix math/code/web 45/20/35; OLMo 2 GSM8K 24→67|W12; T461-463|Includes synthetic math; too much cuts knowledge|R|P|Compare two mixes|
|135|Curriculum by what the model already knows|T192-194|Track tokens across shards|E10|P (stretch)|Make it non-stretch or say so|
|136|School-like curriculum, class 1 to PhD|T44, 184-192, 686-687|Hoped NCERT would help|E10|P|Difficulty-ordered arm|

### L. Tokenizer and fertility

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|137|Fertility is the real data budget|L234; T469-474; W18|500B Hindi tokens can be far fewer words|E2, R|F||
|138|V4 131K Kronecker-aware tokenizer; weak on Tamil, Telugu|T472, 481|Words reached per language|E2|P|Name it in E2's list if it is not BrahmicTokenizer|
|139|Fertility targets for code, math, science, agentic|T480; A|"How can I even talk about fertility"|E3|F|Also state *targets*, not only measures|
|140|Vocab size trades training speed for model size|T46, 480-481|Bigger vocabulary, fewer tokens|E4|F||
|141|Embedding/head cost, weight tying, Kronecker embeddings|T96-105|~1B of a 1B model's parameters|E4 (share)|P|Note factorised embeddings|
|142|Standard word count: FLORES-200|T619-627|Same benchmark for all|E2|F||
|143|Instructor's "higher fertility" means closer to 1|T732-734|Inverted wording|none|M|Define the direction once|
|144|Newer tokenizers cut tokens sharply|T749|106 → 66 → 19 tokens in the demo|E2|F||
|145|High fertility shrinks useful context|T751-757|4096 tokens may hold ~400 words|R|P|Words-per-context figure|
|146|Tokenizer training data must match the corpus|T410-413; L240|Unseen data gives errors; answer deferred|E4|P|State tokenizer corpus mix, including math, code, JSON|

### M. Alignment, perspective, inference, report

| # | Concept | Where | What was said or shown | By | Q | Action |
|---|---|---|---|---|---|---|
|147|Where do alignment and preferences come from?|T478|Asked directly|E9|F|But see contradiction 4|
|148|India or Asian perspective vs Western narrative, without chauvinism|T451-452, 476-478|Uranium, colonial history, "European problems"|E8|P|Add geopolitics and colonial-history items|
|149|"DNA": later stages cannot fix pretraining|T452, 674-679|Fine-tuning open models is not enough|E9|P|Test it explicitly|
|150|Temperature and determinism|T735-743|Creativity setting dropped by frontier APIs|none|M|Fix and report generation settings in E11 and evals|
|151|Short, concrete, graph-led, original|T474, 481-482; A|Longer scores lower; no 12-page dump|R, presentation|F||

## Top 15 gaps, ranked

Sizing uses the plan's own figure: one 100M-token proxy run is about 5–7 h on the Mac.

1. **Coding, agentic, math and science have no eval and no data arm.**
   - Add a 10-benchmark scorecard with fixed subsets: LiveCodeBench, HumanEval, MMLU-Pro, GPQA, a math set, a tool-calling or agent set, MILU, IndicIFEval, IN22, IPI.
   - Run it on Gemma 4 E4B and 12B on the Mac, and 31B Q4 overnight.
   - Add proxy arms for code permissive vs StarCoder-only and code share 0/15/35/60%, scored on held-out math, code, general and Indic bpb.
   - `docs/research/2026-12-22-benchmarks-and-gemma4.md` already proposes such a scoreboard. The spec did not adopt it.
2. **Make E11 a controlled synthetic study.**
   - Generator family: fast, reasoning, translation.
   - Style: rephrase, Q&A, textbook, translate.
   - Synthetic share: 0/10/30/50/70/90%.
   - Variants per seed: 1/4/16.
   - Also record verification pass rate, diversity, teacher licence, temperature and cost per accepted token.
   - Screen generators on the Mac, then run proxy arms only for the survivors on Kaggle.
3. **Build the two-stage classifier.**
   - A local LLM labels ~5–20K Indic, Indian-English and English docs 0–5; Sourav checks a few hundred.
   - Train fastText or a small encoder, with a quality head and a topic head.
   - Report agreement, per-language retention across thresholds, and failure cases. All on the Mac.
4. **Ablate the always-on channel.**
   - Indic 0/4/8/15/30% of each batch, fixed versus selector-controlled.
   - Score Indic, English and code bpb.
   - The instructor said 8% is untested, so this is an easy original result. About 10 runs.
5. **Run the seed-mining loop for one Indic domain or language.**
   - Seed pages, then fastText, then mine FineWeb-2 samples, for 3 iterations.
   - Report yield, precision on 200 hand checks, and drift.
   - Then one proxy arm with the mined data. CPU only.
6. **Measure extraction and text hygiene.**
   - Take ~2K raw Indian pages: naive strip vs trafilatura vs browser render.
   - Report garbage-token rate, ghost tags, mojibake and detached viramas.
   - Add one proxy arm, naive vs clean. Mac only.
7. **Test proxy validity.**
   - Run 5–6 arms at two or three scales (for example 25M, 100M and 300M tokens, or two model sizes).
   - Report Spearman rank correlation.
   - Without it, "ranks sources for a 40B" is untested. Kaggle.
8. **Ablate repetition.**
   - Fix the token count and vary unique data: 1, 2, 4, 8 and 16 epochs.
   - This gives a measured version of widget 3 and feeds the supply ledger. 5 arms.
9. **Test preference source and the "DNA" claim.**
   - Score the teacher (Gemma 4) on IPI before using it.
   - Compare teacher-generated, human-written and primary-source-grounded preference pairs.
   - Compare the IPI shift from the pretraining mix (proxies) with the shift from LoRA.
   - Add red-team, geopolitics and even-handedness items.
10. **Measure golden-proxy bias, with a mini selector.**
    - On an E6 checkpoint, take the gradient cosine between an English-heavy or Indic-inclusive proxy and batches from each source.
    - Optionally one arm selecting 40% by that score.
    - This tests the 0.876 and "Indic undervalued" claims. Hours on the Mac.
11. **Add code-mixed and romanized Indic.**
    - Hinglish, Tanglish and Banglish in fertility (E2), filter retention (E5) and the atlas, including IndicXlit-style text.
    - No extra training needed.
12. **Ablate the anneal reserve.**
    - Branch from a B0 checkpoint and change only the last 15% of tokens.
    - Compare: continue B0; math/code/web 45/20/35; the same with an Indic high-quality share.
    - Each branch costs only the tail of a run.
13. **Test curriculum and mixture schedule.**
    - E10 has one pair and is marked stretch.
    - Add web-heavy to code/STEM-heavy vs a constant mix at equal totals.
    - In R, decide on seeded growth and freeze the tokenizer first.
14. **Add a post-training, RL and reasoning data section with a verifier audit.**
    - Sources and share for tool traces, SWE trajectories, reasoning traces and long context.
    - Run graders and unit tests on a few hundred items each and report false passes.
15. **Add a supply, locked-data and release section.**
    - Ledger: unique × epochs + synthetic = target, in both words and tokens, with compute cost.
    - OCR probe: character error rate on ~100 public-domain Indian book pages.
    - Token count of the Sanskrit/epics corpus.
    - List of locked institutional sources.
    - Release licence for model and data.

## Plan versus teaching: contradictions and tensions

1. **Token budget.**
   - The plan says ~10–15T for 40B, which is 250–375 tokens/param.
   - The instructor's stated target is ~100–150 (T332-334), which is 4–6T.
   - The 10–30T hunch (T338) supports the higher figure, but it was a cohort target, not a 40B calculation.
   - Show both and justify with the supply ledger and the repetition limit.
2. **Internal.** The plan says the always-on channel, anneal reserve, two-stage classifier and golden proxy are "all implemented and tested here". The experiment table has no always-on or anneal arm, builds no classifier and runs no selector. Only the golden-proxy firewall idea appears.
3. **Western teacher for India preferences.** E9 generates them with Gemma 4. The class warns that Western data carries a Western view (T451-452) and that humans must judge preferences (T313). Reviewing 100 of 500 only partly answers this.
4. **LoRA as the alignment route.** The instructor says fine-tuning cannot fix the pretraining "DNA" (T674-679). E9 is fine as a test of that claim. R should not present post-training as the source of India-first behaviour unless E9 shows it.
5. **Course cleaner vs Indic text.** Widget 17's `clean_text()` strips U+200B–200D. That range includes ZWNJ and ZWJ, which change how some Indic conjuncts render (my own background knowledge, not checked here). Do not copy that rule; test it in the script-integrity audit.
6. **Licence stance.** The plan is stricter than the instructor's "grey line" (T458, 503). It matches lesson §9 and flashcard 6, so keep it and say why.
7. **Share-alike.** Wikipedia-Indic is an arm, but the class says share-alike limits a permissive release (T457). The plan states no release licence.
8. **Risks, not contradictions.**
   - A 100M-token proxy may be unable to show the per-snapshot vs global effect.
   - Arms swap *tokens* at a 64K vocabulary, so high-fertility sources deliver fewer words. Disclose this, or add a words-matched check.
   - Eleven or more experiments strain the "short report" ask. Keep the body tight and move detail to the repo.

**Not a contradiction:** the plan's "verified Indic ≈ 51.5B" differs from widget 11's 64B only because 64.3B includes 12.8B English. The source survey records this.
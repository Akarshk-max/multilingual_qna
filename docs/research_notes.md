# Research Notes — ITU Multilingual Health QA

## Key Insights So Far
1. mT5-large covers English, Swahili, Amharic in pretraining but NOT Akan or Luganda
2. Aya-101 (13B) covers Akan/Twi natively — potential upgrade after baseline
3. Health domain has constrained vocabulary (~2000 concepts) — transfer is more feasible than general NLP
4. ROUGE rewards lexical overlap with reference, not medical accuracy — optimize for phrasing similarity
5. Competition likely weights all language subsets — low-resource improvement has high marginal value

## Idea Backlog

| Idea | Expected Gain | Effort | Priority | Status |
|------|---------------|--------|----------|--------|
| bf16 fix | Critical | 1 line | P0 | 🔜 Next |
| Curriculum learning (Eng first) | Medium | 2 hours | P2 | Backlog |
| Upsample low-resource languages | Medium | 1 hour | P2 | Backlog |
| Back-translation augmentation | Medium-High | 4 hours | P3 | Backlog |
| Switch to Aya-101 | High | 8 hours | P3 | Backlog |
| Ensemble mT5 + AfriTeVa | High | 12 hours | P4 | Backlog |
| Per-language beam/length tuning | **HIGH (recall-bound)** | 2 hours | **P1** | 🔜 Next — see 05-31 |
| min_length + length_penalty (under-gen fix) | **HIGH** | 1 hour | **P1** | 🔜 Next — see 05-31 |
| Translate→answer→translate pipeline | Unknown | 6 hours | P5 | Research needed |

---

## Research Sessions

### Research Session — 2026-06-19 ("Stuck after retrieval": is generation tanking a pipeline flaw? — NO. The real flaw is under-investing the Judge column + never fine-tuning the retriever)

**Context:** User feels stuck. Symptom: retrieval-copy keeps winning, generation ROUGE keeps "tanking."
Question: flaws in the RAG pipeline, or are we not focusing on something? Did web research on the
generation-vs-copy ROUGE question + professional methodology from the closest analog shared task.

#### ⚠️ CORRECTION (later same day, 2026-06-19) — competition rules + already-confirmed state supersede parts of this session
The user surfaced two official rules that overturn the per-column premise this whole project was built on:
1. **All 3 Target columns MUST be identical per row** (one answer scored by R1F1 + RLF1 + Judge). The
   "PF-A: columns scored independently" finding was a lenient *public* grader; **the final standings enforce
   identical columns** (user-confirmed). So per-column "single-variable" submissions don't survive final eval.
2. **AfroLM BertScore F1** (multilingual semantic, 23 African langs) also evaluates top solutions → Amharic is
   no longer purely "ROUGE-artifact / unwinnable," and AfroLM is usable **offline as a low-resource proxy**.

**And the project already acted on (1)** (per MEMORY.md, ahead of these session docs):
- **NEW BEST 0.619392, rule-compliant** — all 3 columns = the same copied human answer (+0.0247).
- **Copy beats the 14B on judge: 0.789 vs 0.6941.** Real human helpline answers ARE good judge answers →
  "don't copy into TargetLLM" was WRONG. **Judge bar is now 0.789.**
- **RAFT generation FAILED** (chatty, below no-context on ROUGE, all 4 Eng subsets) → shelved. So the
  "P1 — Judge-column rebuild via RAFT" recommendation below is **DEAD**; generation lost under the real regime.
- Retrieval serves **77.7%** of the test set.

**Revised conclusion:** under enforced identical-columns, the winning per-row answer is a *copied human answer*.
The only lever that lifts ROUGE + Judge + AfroLM at once is **retrieving the right human answer more often** →
**fine-tune the retriever** (user's chosen next bet). The embedder-finetune lever below (was P1) is now THE plan;
RAFT/judge-rebuild and per-column RL-shaping are retired. Cross-encoder rerank + candidate-union stay as
follow-ons. AfroLM-as-offline-proxy is a free measurement unlock to add to the val harness.

#### Finding 1 — Generation tanking on ROUGE is EXPECTED, not a bug (literature confirms)
ROUGE = lexical n-gram overlap vs a *specific* reference. Our data is recurring-FAQ helpline answers, so the
nearest train answer ≈ the reference → copy wins overlap by construction. A generator writes
semantically-correct-but-lexically-different text → ROUGE punishes it even when the answer is good.
**Our own numbers already prove this**: LLM-Judge ~0.69 on the model answers >> their ROUGE — the judge
agrees the generated text is decent; ROUGE just can't see paraphrase. Confirmed by survey lit: "ROUGE's
focus on lexical overlap inherently favors extractive/retrieval approaches... underestimating abstractive
generation even when semantically equivalent." → **Stop trying to beat copy with generation on the two ROUGE
columns (0.74 of the score). That is a structural dead-end.** We are not stuck; we correctly let retrieval
own ROUGE.

#### Finding 2 — What we're NOT focusing on (the real answer)
**(a) The Judge column (0.26 weight) is generation's correct home and has been frozen since 2026-06-09.**
Same stale old-mT5/AQ14B answers (template echo, truncation, dup collapse) carried byte-identical through
every "new best." The judge rewards exactly what generation produces (complete, fluent, in-language,
relevant). The closest analog — **AraHealthQA 2025**, a generative health-QA shared task — was WON
(subtask 3, "RetAug") by RAG → fine-tuned LLM *synthesizing* answers from retrieved contexts, scored on
**BERTScore** (semantic, like our judge). Math: judge 0.6941 → 0.80 is ≈ **+0.029 LB** (0.11 × 0.26), bigger
than our last two LB gains combined, on a totally untouched lever. The English-RAFT notebook to do this is
already built and unrun.
**(b) The ROUGE ceiling is retrieval+selection quality, not generation.** English weighted R1 0.65 vs
oracle@3 0.7153 = **0.065 of pure selection headroom**; HistGBR ranker captured only 28%. And the oracle is
only measured @3 — a better retriever/reranker raises the ceiling itself.

#### Finding 3 — Concrete flaws / untapped levers in the current pipeline
1. **Off-the-shelf BGE-M3, never fine-tuned.** Every multilingual-retrieval winner cited fine-tunes the
   embedder contrastively (in-batch + hard negatives) on in-domain pairs. We have ~30k QA rows (lit says
   1–5k suffices for a narrow domain). A retriever fit to OUR question-paraphrase pairs finds better
   neighbors → **raises the oracle ceiling itself**, which selection alone cannot. Directly attacks the weak
   subsets: native-BGE LOST to char on Lug/Aka — the classic symptom of a mis-fit embedder, not a missing
   language. **Likely the single biggest untapped ROUGE lever.**
2. **RLF1 (0.519) lags R1F1 (0.600) by 0.08.** ROUGE-L is LCS (order/length-sensitive). Copying a whole
   neighbor that's longer/reordered vs the reference tanks LCS while unigram recall survives. We have a
   SEPARATE TargetRLF1 column — per-subset **length/order shaping (trim to reference-length distribution)**
   is a cheap CPU RL-specific lever never pulled.
3. **Hybrid retrieval dismissed too early.** We rejected RRF twice because *score-averaging* diluted dense
   with a weaker arm. Winners don't average — they **union candidate pools** (dense ∪ BM25) and let a
   reranker sort. Sparse catches exact-term hits (drug names, acronyms) dense misses. Revisit as
   candidate-union, not score-fusion.
4. **No cross-encoder reranker.** Lit: cross-encoders give +10–25% over pure retrieval; multilingual winners
   used 6 rerankers + weighted voting. Replace/augment HistGBR with a cross-encoder over **top-10** (not
   top-3) to capture more of the selection gap and widen the candidate pool.
5. **HyDE / asymmetric Q→A retrieval never tried.** We only match question→question. Generating a
   hypothetical answer (or expanding the query) and retrieving by it helps where question phrasing varies —
   i.e. the low-resource subsets.

#### Honest gap math (0.594 → leaders ~0.72)
Selection-squeezing alone caps near the oracle (~0.715 English R1) and can't close 0.125. Closing it almost
certainly needs BOTH (a) a much stronger Judge column (generation/RAFT) AND (b) a fine-tuned retriever that
lifts the ceiling. Those are the two big bets; the rest are incremental.

#### Recommended Next Experiments (priority; → Plan before coding)
1. **P1 — Judge-column rebuild via RAFT generation** (the deferred English-RAFT notebook). Biggest untouched
   weight (0.26), generation's correct home, notebook already built. Est. +0.02–0.03 LB. One-variable
   submission (ROUGE cols byte-identical) → judge delta reads straight off the LB.
2. **P1 — Fine-tune BGE-M3 on in-domain QQ pairs + hard negatives.** Only lever that raises the retrieval
   *ceiling*; helps weakest (low-resource) subsets most. GPU, ~1 session. Re-run NB-A retrieval with the
   fine-tuned encoder and re-A/B vs char/pivot.
3. **P2 — Cross-encoder reranker over top-10** (replace/augment HistGBR). Captures more of the 0.065 English
   selection gap; the clearest "+10–25%" lever in the lit.
4. **P2 — RL-specific length/order shaping** of the copied answer for TargetRLF1 (CPU, attacks the 0.08
   R1–RL gap directly).
5. **P3 — Candidate-union hybrid (dense ∪ BM25) → reranker** (not RRF score-fusion).
6. **P3 — HyDE / asymmetric Q→A retrieval** for low-resource subsets.

#### Rejected / not revisiting
- **Generation to win the ROUGE columns** — structural dead-end on copy-friendly FAQ refs (Finding 1).
- **RRF score-fusion** — lost twice; the salvageable idea is candidate-UNION + reranker, not averaging ranks.
- **Amharic ROUGE** — still a metric artifact (Ge'ez stripped); judge-only, unchanged.

Sources: [AraHealthQA 2025 shared task](https://arxiv.org/html/2508.20047v2) ·
[Multilingual healthcare QA shared-task overview](https://aclanthology.org/2025.nlpai4health-main.5.pdf) ·
[Cross-encoder reranking for RAG (+10–25%)](https://towardsdatascience.com/advanced-rag-retrieval-cross-encoders-reranking/) ·
[Fusion-in-Decoder / multi-passage synthesis (RAG survey)](https://arxiv.org/html/2407.13193) ·
[Fine-tuning BGE embeddings with hard negatives](https://huggingface.co/blog/nvidia/domain-specific-embedding-finetune) ·
[Hurdles in long-form QA — ROUGE inadequacy](https://arxiv.org/pdf/2103.06332)

### Research Session — 2026-06-11 (⚠️ MAJOR: kNN-copy over train answers beats the fine-tuned models on most subsets — RAG pivot validated before building anything)

**Context:** User proposed pivoting from pure fine-tuning to a RAG design (retrieve top-k, feed in-prompt).
Before designing, ran the decisive gate locally on CPU: per subset, retrieve the nearest **train** question
for each **val** question (char 3–5gram TF-IDF, `min_df=2` — language-agnostic, zero model coverage needed)
and score the *copied* train answer against the val reference with the official `rouge_score` scorer.
Script: `src/knn_copy_diagnostic.py`.

**Result — top-1 lexical copy (NO model, NO GPU) vs best fine-tuned model val R1:**
| Subset | copy R1 | copy RL | best model R1 | Δ (copy − model) |
|---|---|---|---|---|
| Lug_Uga | **0.5377** | 0.4994 | 0.2260 (Sunbird-32B) | **+0.31 — copy 2.4× the model** |
| Swa_Ken | **0.6085** | 0.5648 | 0.3305 (AQ14B) | **+0.28** |
| Eng_Ken | **0.6257** | 0.5758 | 0.4470 (AQ14B) | **+0.18** |
| Eng_Uga | **0.5750** | 0.5187 | 0.4864 (AQ14B) | +0.09 |
| Aka_Gha | **0.3843** | 0.2183 | 0.3218–0.3647 (mT5) | +0.02–0.06 — and no model covers Akan |
| Eng_Eth | 0.5605 | 0.5284 | 0.5969 (AQ14B) | −0.04 (model wins) |
| Eng_Gha | 0.3384 | 0.2069 | 0.4555 (AQ14B) | −0.12 (model wins) |
| Amh_Eth | 0.0297 | 0.0297 | 0.038 | n/a — ROUGE artifact, judge-only subset |

- **Weighted copy R1 mean 0.4661** vs AQ14B's 6-subset 0.392 and the LB-best submission's R1F1 0.3872.
- Why it works: helpline FAQ data — recurring questions with shared reference phrasing. Eng_Eth/Eng_Uga have
  25–28% near-duplicate questions (top-1 sim > 0.9); all subsets have high median question similarity.
- **Transfer check passed:** test→train top-1-sim distribution ≈ val→train on every subset (e.g. Eng_Uga med
  0.856 vs 0.844; Lug 0.543 vs 0.546) → val copy-ROUGE is a faithful predictor of test behavior.

**Implications (reorders everything):**
1. **Retrieval is the backbone; generation is the refiner.** The train answers ARE near-references.
2. Luganda/Akan coverage problem dissolves — retrieval needs no language coverage. The Akan floor (last
   remaining) is likely best lifted by retrieval, not by hunting a Twi-capable model.
3. The 3 Target columns should finally be differentiated: retrieval-copy/consensus → TargetR1F1/TargetRLF1;
   fluent model answer (fused with retrieved context) → TargetLLM (copy of a *different* question's answer
   risks judge relevance penalties; generation fixes relevance while keeping phrasing).
4. Upgrade path: top-1 copy → top-k consensus (MBR-style: pick retrieved answer with max mean ROUGE vs the
   other k−1) → hybrid retrieval (word+char TF-IDF/BM25 + dense, RRF) → RAG prompting of existing models
   (top-k Q-A exemplars in-prompt, no retrain) → RAFT fine-tune (leave-self-out retrieval during training).
5. Guardrail: low top-1-sim rows (e.g. < ~0.4) are where copy is off-topic — route those to the generator;
   tune the threshold on val. (Sunflower-32B Luganda tokenization audit — length caps wrong, training truncation bug)

**Context:** New model line for the Akan/Luganda gap — **Sunflower-32B** (Sunbird AI, Qwen-based, CPT on
Ugandan languages; vocab 151669, EOS 151645), LoRA fine-tuned on `Lug_Uga` only
(`sunflower32b_luganda`, CELL 1 config). Audited generation caps + `MAX_SEQ_LEN` against the real
tokenizer on `Lug_Uga` Train (n=3383) / Val (n=846). Exact tokenizer counts (not estimates).

**Decisive number — Luganda fragments at 3.30 tokens/word** under the Sunflower tokenizer (~3× English's
~1.3). So every token budget set "in words" is effectively ~3× too small. Drives both problems below.

**Reference answer token distribution (Train, ~identical in Val):**
- ANSWER tokens: median **219**, p90 **508**, p99 **719**, max **1128**.
- PROMPT tokens: median 44, p95 67, max 142 (tiny — answers get nearly all the budget).
- FULL prompt+answer seq: median 267, p90 553, p99 766, max 1188.

**Problem 1 — generation cap too small.** `max_new_tokens=256` truncates **43% of references** mid-answer.
Trade-off: 384→23%, 448→15%, **512→9%**. `min_new_tokens=40` is fine (over-gens only ~3%; p5≈44–48).
→ **Set `max_new_tokens=512`** (sweet spot; p95-complete would be ~588 but costs beam time for the rare tail).

**Problem 2 (the dangerous one) — training-side truncation teaches early-stopping.** With `MAX_SEQ_LEN=512`,
CELL 7's logic cuts the answer to fit AND overwrites the cut point with EOS (`answer_ids[-1]=EOS_ID`).
Result: **14.2% of Luganda examples (479 train / 120 val) are explicitly taught to stop mid-answer.**
Median **66** answer tokens lost on those rows, max **676** (back half of a full answer). This is baked
into the weights — not fixable at inference — and is a prime suspect for the project's long-standing
under-generation behavior. → **Raise `MAX_SEQ_LEN=768`** (fits p99=766; full max would need 1216, wasteful;
96 GB GPU affords 768 easily). **Requires a retrain.** This is the higher-priority fix of the two.

**Priority order:** (1) 🔴 `MAX_SEQ_LEN` 512→768 (retrain; fixes corrupted training signal on 14% of data);
(2) 🟠 `max_new_tokens` 256→512 (free, inference-only; un-truncates 34% more answers); (3) 🟢 `min_new_tokens`
leave ~40–48. Method: load only the tokenizer (CPU) and replicate CELL 7 tokenization exactly to measure
the real EOS-on-truncation event, not a generic chat-template count.


### Research Session — 2026-06-05 (AfriqueQwen-14B background + run-1 analysis + corrected interpretation)

#### Model identity (web research)
- The model is **`McGill-NLP/AfriqueQwen-14B`** (the download notebook's `AfriqueLLM/...` org was wrong).
  = **Qwen3-14B-Base** + **continued pre-training (CPT) on ~26B tokens** across **20 African languages**
  (FineWeb2 / WURA / MADLAD-400, UniMax sampling: high-resource capped ~1B tokens, low-resource upsampled
  up to 5 epochs). Paper: *AfriqueLLM* (arXiv 2601.06395). License CC BY 4.0.
- Aggregate benchmarks (not our task): AfriMMLU 52.2, Belebele 74.6, FLORES 63.8, SIB-200 82.6, overall 63.6.
  Paper finds Qwen3 base preserves high-resource ability best post-CPT, beating Gemma/Llama peers by 15–35%.

#### COVERAGE FINDING (decisive for strategy)
The 20 CPT languages include **Swahili and Amharic** but **NOT Akan/Twi and NOT Luganda**.

| Our subset | mT5-large | AfriqueQwen-14B |
|---|---|---|
| Eng_* | ✅ | ✅ (Qwen base) |
| Swa_Ken | ✅ | ✅ CPT |
| Amh_Eth | ✅ (weak mC4) | ✅ CPT |
| Aka_Gha (Twi) | ❌ | ❌ **not in the 20** |
| Lug_Uga | ❌ | ❌ **not in the 20** |

→ AfriqueQwen is **not a universal replacement**. It is the right model for Eng/Swa/Amh; Akan+Luganda still
need mT5 or NLLB-200 (NLLB covers `aka_Latn`/`lug_Latn` natively). This locks in a **regime/routing** design,
not a single model. (NLLB direction from the 06-04 note stays alive — specifically for Akan/Luganda.)

#### Run-1 result interpretation (corrected)
Run-1 trained on **6 subsets** (Eng×4 + Swa_Ken + Amh_Eth), LoRA r=16 α=32, lr 1e-4, ~2.3 epochs.
- **English: decisive win** — avg R1 **0.496 vs mT5 0.333 (+0.16)**, R2 roughly doubles (Eng_Eth 0.19→0.45).
  Both runs have healthy gen/ref ratios (0.95–1.30) → the gain is **model quality, not length**.
- **CORRECTION to an earlier (wrong) read**: Swahili & Amharic were **trained**, not zero-shot. So this run
  does NOT demonstrate zero-shot transfer. Swahili 0.20→0.33 is a real but modest *trained* gain.
- **Amharic alarm**: ~~0.038 despite being trained AND CPT-covering Amharic → floor is deeper than
  model/coverage; suspect data scale / Ge'ez handling.~~ **❌ OVERTURNED 2026-06-05 (see the later session
  below).** The 0.038 is a **`rouge-score` metric artifact** — the scorer strips Ge'ez, so a *perfect*
  Amharic answer scores ROUGE ≈ 0. Amharic ROUGE is unwinnable for ALL teams (R1+RL = 0.74 of the weight).
  The model/data/coverage are NOT the problem. Amharic's only winnable signal is the LLM-Judge (0.26).

#### Honest caveat on "bigger model → better score"
Metric = lexical overlap + LLM-judge vs a SPECIFIC reference, not correctness. A 14B writes fluent answers
in its own words, which can *diverge* from reference phrasing. The 14B's real ROUGE wins here are mechanical
(kills mT5's mode-collapse/duplicate outputs; generates to proper length) — **verify every gain on val ROUGE,
don't assume it from model size.**

#### Decoding / generation knobs — status for AfriqueQwen
- Current `_SUBSET_GEN_KWARGS` are **mT5 hand-me-downs** (min_new_tokens 70–84 for mT5 under-gen). Qwen
  over-generates (Eng_Ken 1.30, Eng_Uga 1.15) → forcing length likely costs precision. **Re-tune per subset.**
- **Batch-subset bug** (`get(bs[0])` → whole-batch params) must be fixed first or tuning measures noise.
- MBR decoding (ROUGE utility) + per-Target-column utilities (Rouge1→TargetR1F1, RougeL→TargetRLF1) remain
  the top metric-aligned, inference-only levers (see 05-31 decoding-knob catalogue). Defer MBR *training* (MRT).
- RAG: only the **k-NN-over-train-answers** flavour helps ROUGE (retrieve reference-like phrasing); generic
  knowledge RAG does not move this metric.

#### Capacity / full-FT note
Full FT of 14B is **VRAM-infeasible on 48 GB** (~80 GB for weights+grads+optimizer), independent of the
disk-checkpoint issue. An in-memory train→stop→val→test loop solves *disk*, not *VRAM*. To actually try full
FT, use the **8B** (borderline feasible) or 8-bit optim + ZeRO offload. Cheaper first step: **LoRA rank 32/64.**

---

### Research Session — 2026-06-05 (⚠️ MAJOR: the Amharic "floor" is a ROUGE metric artifact, not a model/data failure)

> This OVERTURNS the "Amharic alarm" paragraph in the session above AND Finding 4 (05-31). The Amharic
> floor was never a model or data problem — `rouge-score` cannot see Ge'ez script. Verified empirically.

#### The finding — `rouge-score` deletes all non-Latin script before scoring
The library's default tokenizer (`tokenize.py`), after `.lower()`:
```
NON_ALPHANUM_PATTERN = r"[^a-z0-9]+"   # every non-[a-z0-9] char → space
VALID_TOKEN_PATTERN  = r"^[a-z0-9]+$"  # any token not pure a-z0-9 is dropped
```
Every Ge'ez char — and Akan's ɛ (U+025B) / ɔ (U+0254) — is non-`[a-z0-9]`, so it is **erased before scoring.**
Verified locally (`pip install rouge_score`):
- `tokenize.tokenize(amharic_ref, None)` → `[]`.
- **Identical Amharic text → ROUGE-1 = 0.0** (a *perfect* Amharic answer scores zero).
- Two *unrelated* Amharic sentences sharing only the Latin token "HPV" → **R1 = 1.0** (both reduce to `['hpv']`).
  → The 0.038 "floor" is **pure leaked Latin acronyms** (HIV/HPV/B), not Amharic content.
- Unicode tokenizer `re.findall(r'\w+', text.lower(), flags=re.UNICODE)` restores it: identical→1.0,
  overlapping→0.778, Ge'ez tokens survive.

#### The COMPETITION uses the same library → Amharic ROUGE ≈ 0 for everyone
Phase-1 metric: **ROUGE-1 F1 (0.37) + ROUGE-L F1 (0.37) + LLM-as-Judge (0.26)**, weighted mean. Spec says
ROUGE is "via the **rouge-score library**" → default tokenizer → Amharic R1/RL ≈ 0 for *all* competitors.
Corroboration: top solutions get an *extra* **AfroLM BertScore** (multilingual, 23 African langs) — they
added a multilingual semantic metric *because* plain ROUGE can't see African-language content.

#### Three hypotheses (the original question) — ALL ELIMINATED for Amharic
- **CSV corruption?** NO. `sft_data/Train.csv`: 29,815 rows, counts match comp exactly, 0 nulls (1 empty
  input), Amharic outputs 79% Ge'ez, **0 mojibake, 0 U+FFFD**, NFC-normalized in `clean_text`.
- **Wrong model for Amharic?** NO. Base CPT covers Amharic + it was trained; code is correct (completion-only
  masking, EOS, MAX_SEQ_LEN=512). We just *couldn't see* quality — the metric is blind to Ge'ez.
- **Training bug?** No material bug for Amharic learning.

#### Implications — re-scope Amharic to JUDGE-ONLY
On Amharic rows **~0.74 of the weight (R1+RL) is structurally ~0 for ALL teams** — unwinnable. The **only
winnable Amharic signal is the LLM-Judge (0.26)** (factual accuracy, completeness, language appropriateness).
1. **STOP optimizing Amharic for ROUGE** — upsampling / more epochs / better coverage cannot move 0.74 of the
   Amharic weight. The old "EXP-2 upsample Amharic" priority is **dead for ROUGE**.
2. **Optimize Amharic for the judge**: complete, fluent, correct Amharic; never emit English on Amharic rows.
3. Same tokenizer slightly deflates Akan (ɛ/ɔ fragment) but Akan is mostly a–z.

#### Bugs in `afrique-14b_lora-1.ipynb` Cell 9/10 that hurt the *winnable* Amharic component
- **Amharic decoding truncates**: `Amh_Eth` uses `min_new_tokens=0, early_stopping=True, max_new_tokens=128`
  → audit found 34% of Amharic answers end mid-sentence, some 1-word → hurts judged *completeness*.
- **Batch-subset bug**: `kw = _SUBSET_GEN_KWARGS.get(bs[0], ...)` applies row-0's params to the whole batch.
- **Inference truncation 256 < train 512**.

#### Local-eval recommendation (not a fix to the LB metric)
Keep default `rouge-score` for LB-prediction (matches official). ADD a *separate, clearly-labeled* Unicode
scorer only to *see* Amharic/Akan quality + track a judge proxy. (Docs-only for now per user; no code changed.)

---

### Research Session — 2026-05-31 (Generation-quality autopsy of the 2 baselines)

#### Context
Two submissions saved (3ep LB 0.2571, 6ep LB 0.2788). Before tuning decoding blind, inspected
what the model actually emits on the test set vs reference-answer style. Goal: find WHY ROUGE is
low so EXP-5 targets the real bottleneck.

#### Finding 1 — THE MODEL SYSTEMATICALLY UNDER-GENERATES (primary ROUGE cap)
Generated word-count as % of reference word-count (Val refs):

| subset   | ref_w | 3ep gen | 6ep gen | 6ep ratio |
|----------|-------|---------|---------|-----------|
| Eng_Uga  | 99    | 21      | 30      | **30%** ← largest test subset (744) |
| Eng_Ken  | 76    | 19      | 21      | **27%** |
| Lug_Uga  | 79    | 29      | 31      | 39% |
| Swa_Ken  | 84    | 31      | 40      | 47% |
| Amh_Eth  | 21    | 11      | 10      | 48% |
| Eng_Gha  | 77    | 32      | 45      | 58% |
| Aka_Gha  | 103   | 43      | 65      | 64% |
| Eng_Eth  | 25    | 22      | 24      | **99%** ← only well-matched subset |

- ROUGE is recall-sensitive; you cannot recall reference n-grams you never emit. Generating ~30% of
  the reference length structurally caps ROUGE-1/2/L regardless of content quality.
- **Cross-check that length IS the lever**: 6ep generated LONGER than 3ep on every subset AND scored
  higher LB (0.2788 vs 0.2571). Length and score move together. The single best subset (Eng_Eth) is
  the one where gen length matches reference (99%).

#### Finding 2 — ROOT CAUSE is the decoding config, not the weights
Generation (CELL 16/17): `num_beams=4, length_penalty=1.0, no_repeat_ngram_size=3, early_stopping=True`,
`max_length=256`, **no `min_length`**.
- `early_stopping=True` + `length_penalty=1.0` + no `min_length` = beams terminate at the first EOS with
  zero pull toward longer sequences. mT5 fine-tuned on QA learns a short "safe" answer and stops.
- `max_length=256` is NOT the binding constraint for most subsets (gen median 21–66 words << cap); the
  model stops early on its own. (Akan/long Eng_Gha may occasionally clip, minor.)

#### Finding 3 — MODE COLLAPSE on Eng_Uga / Eng_Ken (secondary)
- Eng_Uga: 27% of 744 outputs are EXACT duplicates. One generic answer repeated 28×:
  *"This is a question about, HIV/AIDS. Yes. HIV can be transmitted from mother to child during delivery."*
  Eng_Ken: 12–16% duplicates.
- Cause: (a) input template `"This is a question about, {topic}."` primes a short templated answer;
  (b) beam search amplifies the single most-probable generic continuation when the model is unsure.
- The existing `postprocess()` only dedupes sentences WITHIN one output — it cannot fix identical
  outputs ACROSS different questions. Forcing longer generation (min_length) should push the model
  past the generic stub and reduce collapse as a side effect.

#### Finding 4 — ~~Amharic is a DATA problem, not a decoding problem~~ ❌ WRONG — OVERTURNED 2026-06-05
> **This finding is incorrect.** Amharic's low ROUGE is a **metric artifact**: `rouge-score` strips Ge'ez,
> so a perfect Amharic answer scores ~0. It is NOT data scarcity and NOT fixable by upsampling. See the
> 2026-06-05 session ("the Amharic floor is a ROUGE metric artifact"). Original (wrong) text kept below.
- ~~Amh_Eth outputs are coherent, unique Amharic (0% duplicates) — NOT degenerate. But only 10 words vs
  21 ref, and content is off (rouge1 ~0.02). This is data scarcity (1845 train rows), not generation.~~
  (The "content is off" read was an illusion — the scorer was comparing only leaked Latin acronyms.)
- ~~**Implication: decoding tuning will NOT rescue Amharic.** Amharic needs EXP-2 (upsampling) / curriculum
  / more data.~~ → Correct lever is the **LLM-Judge only**; fix Amharic decoding *truncation* to improve
  judged completeness. ROUGE cannot be rescued for Amharic by anyone.
- ~~rouge_score tokenizes Ethiopic on whitespace fine (not a metric artifact — the low score is real).~~
  **FALSE.** `tokenize.tokenize(amharic, None)` → `[]`; identical Amharic scores ROUGE-1 = 0.0. It IS an artifact.

#### Finding 5 — Metric mix favors fixing length
- LLM Judge (0.4256) >> ROUGE-1-F1 (0.2673) >> ROUGE-L-F1 (0.1871). Two of three scored columns are
  ROUGE, and ROUGE is the bottleneck. Model is already semantically decent (LLM judge) — the cheap win
  is lexical recall via length, which lifts both ROUGE columns without retraining.

#### Recommended Next Experiments (reframes EXP-5 as P1, run BEFORE more training)
1. **EXP-5a — min_length + length controls on the 6ep checkpoint (no retraining, ~1h).** ONE variable
   at a time: (i) add `min_length` (~40–60 tokens), (ii) `length_penalty` 1.0→1.5→2.0, (iii)
   `early_stopping=False`. Measure per-language val ROUGE. Expect biggest lift on Eng_Uga/Eng_Ken/Lug/Swa.
2. **EXP-5b — per-language min_length / length_penalty.** Reference length varies 21→103 words by subset;
   one global min_length is suboptimal. Set targets ∝ per-subset reference median. Eng_Eth already at
   99% → leave alone (don't over-pad short-reference subsets).
3. **EXP-2 — upsample Amh_Eth/Lug_Uga** remains the only lever for Amharic (decoding won't touch it).
4. **Later: differentiate Target columns.** Now that length is the known axis — TargetR1F1 (unigram
   recall) wants longer outputs; TargetRLF1 (LCS) penalizes over-long padding; TargetLLM wants concise
   correctness. Currently all 3 identical. Revisit after EXP-5 establishes the length/score curve.

#### Rejected / De-prioritized
- Blind length_penalty bump alone: length_penalty only re-ranks beams of differing length; with
  `early_stopping=True` and no `min_length` the beams are all short, so there's little to re-rank.
  `min_length` is the dominant knob; length_penalty is secondary.
- Sampling-based decoding to break mode collapse: risky for ROUGE (lowers precision); try length fixes
  first.

---

### Research Session — 2026-05-31 (Decoding knob catalogue + candidate-selection methods)

#### Context
Follow-up to the generation autopsy. Enumerate EVERY tunable generation knob and the textbook
candidate-selection strategies, mapped to our 3 failure modes: (1) under-generation (recall cap),
(2) mode collapse on Eng_Uga/Eng_Ken, (3) Amharic data-scarcity (decoding can't fix it).

#### `generate()` knobs (grouped)
**Length (our #1 lever):**
- `min_new_tokens` ~40–60 → THE fix; bans EOS until floor reached. Dominant knob.
- `early_stopping`: True→**False** (True makes beams quit at first EOS).
- `length_penalty` 1.0→1.5–2.0 (GNMT norm score/len^α; only re-ranks beams of DIFFERING length —
  useless while early_stopping=True + no min_length leave all beams short. Secondary to min_length).
- `max_new_tokens` ~200–256 (not binding now), `exponential_decay_length_penalty` (alt length forcer).

**Beam/search:** `num_beams` 4→6–8 (diminishing); `num_beam_groups`+`diversity_penalty` = diverse
beam search (varied candidate pool, breaks collapse); `num_return_sequences` >1 to expose n-best.

**Sampling (precision risk; mainly to build MBR candidate pools):** `do_sample`, `temperature`,
`top_k`, `top_p` (0.9–0.95), `typical_p`/`epsilon_cutoff`/`eta_cutoff` (niche).

**Repetition:** `no_repeat_ngram_size` keep 3 (can hurt legit repeated health terms on long answers);
`repetition_penalty` 1.1–1.3; `encoder_no_repeat_ngram_size`; `bad_words_ids`/`suppress_tokens`
(could suppress the `"This is a question about"` template).

**Constrained:** `force_words_ids`/PhrasalConstraint/DisjunctiveConstraint (force health vocab —
high effort/risk); `forced_eos_token_id`; `renormalize_logits=True` when stacking processors.

#### Textbook candidate-selection (decode-for-the-metric), ranked by fit
1. **MBR decoding (Minimum Bayes Risk)** ⭐ — sample/beam N candidates, pick the one with highest
   mean ROUGE vs the others (pseudo-refs). Metric IS ROUGE → MBR = "maximize expected ROUGE".
   N=5–10 (N forward + N² ROUGE). Per-column utility (RougeL for TargetRLF1, Rouge1 for TargetR1F1)
   → principled reason to finally differ the 3 Target columns.
2. **Contrastive search** ⭐ (`penalty_alpha=0.6, top_k=4`) — degeneration penalty directly fights
   mode collapse (Finding 3); deterministic, longer/on-topic. No sampling risk.
3. **N-best reranking** — beam n-best reranked by length-prior (per-lang ref median), normalized LL,
   or proxy-ROUGE vs retrieved train answers.
4. **Diverse beam search → MBR/rerank** — plain beams are near-dupes (bad pool); diverse groups give
   variety, then select. Standard pairing.
5. **Length-normalized (GNMT) scoring** — the `length_penalty` α you already have; minimal version.
6. **Self-consistency/voting** — reasoning-task trick; MBR is the grounded version here.

#### Prioritized (all inference-only, cheap→expensive)
| Rank | Lever | Gain | Effort | Risk |
|------|-------|------|--------|------|
| 1 | min_new_tokens 40–60 + early_stopping=False | High | 15m | Low |
| 2 | length_penalty 1.5–2.0 | Med | 15m | Low |
| 3 | per-language min_length ∝ ref median | High | 1h | Low |
| 4 | contrastive search (α0.6,k4) | Med-High | 30m | Low |
| 5 | num_beams 6 + repetition_penalty 1.15 | Low-Med | 20m | Low |
| 6 | MBR w/ ROUGE utility, N=8 | High (aligned) | 2-3h | Med (compute) |
| 7 | differentiate 3 Target columns by utility | Med | +1h | Low |

#### Hard constraints that fall out
- **Per-language is mandatory**: Eng_Eth already generates at 99% of ref → a GLOBAL min_length
  over-pads it and loses precision. Same knob helps 7 subsets, hurts 1.
- **Decoding alignment**: in-training eval decoder (generation_max_length, beams=4) must eventually
  match the final winning decoder, else load_best_model_at_end picks a checkpoint tuned for the wrong
  decoder.
- **Amharic exclusion**: none of these move Amh_Eth (data problem) — don't gate decoding success on it.

#### Rejected / de-prioritized
- length_penalty bump ALONE (no min_length): nothing long to re-rank → near-zero effect.
- Heavy sampling for ROUGE: lowers precision; only justified to build MBR pools.
- force_words_ids health-vocab constraints: high effort/risk, defer until simple levers exhausted.

---

## Earlier Research Sessions

### Research Session — 2026-05-30

#### Context
Reviewing `std_helpline_1.ipynb` for the offline Kaggle run. Three questions: (1) offline-readiness, (2) mT5 not pretrained on all 5 languages — should the 2 uncovered ones be a separate experiment, (3) how is decoding done.

#### Findings

**Offline readiness**
- Notebook IS wired for offline: wheels installed `--no-index --no-deps` (cell 5), model loaded `local_files_only=True` (cell 11).
- BUG: `from datasets import load_metric` (cell 13) — removed in recent `datasets`, and tries to fetch from hub → crashes offline. It's unused (we score via `rouge_scorer`). DELETE the line.
- Stale: cell-0 markdown says "Enable Internet" — contradicts offline design. Keep Internet OFF so stray hub calls fail loudly.
- `rouge_score` + `use_stemmer=True` is offline-safe (own Porter stemmer, no NLTK download).

**mT5 language coverage**
- Covered by mT5/mC4: English, Swahili, Amharic (3/5). NOT covered: Akan (Twi), Luganda (2/5). Confirms earlier note.
- KEY: "not pretrained" ≠ "risky to fine-tune". Fine-tuning is how the model acquires a new language; Latin-script languages acquire BETTER when joint-trained with related high-resource data (shared subwords, health vocab, code-switching). Isolating the 2 into a tiny-data standalone model REMOVES the transfer that helps them most.
- Akan and Luganda are NOT the same risk profile:
  - Luganda = plain Latin (a–z). Representable fine; only issue is scarcity/never-seen → handled by joint train + upsample. LOW risk.
  - Akan = Latin + ɛ (U+025B) / ɔ (U+0254). mT5 SentencePiece has NO byte-fallback (that's ByT5), so if ɛ/ɔ aren't in the frozen 250k vocab they become `<unk>` → info lost on input AND model cannot output them → Akan ROUGE capped regardless of training. This is a vocabulary problem, unfixable by fine-tuning.
- DECISION (unbiased): default = single joint model on all 8 subsets with low-resource upsampling. "Separate experiment" = curriculum and/or coverage-friendly base (ByT5/Aya/AfriTeVa) FOR AKAN ONLY, run and compared per-language. Do NOT carve the 2 out into an isolated model.
- ACTION (cheap, gating): run ɛ/ɔ tokenizer check on Kaggle. All-ok → joint+upsample, no swap. Any UNK → ByT5/Aya for Akan.

**Decoding**
- Final generation (cells 15/16): beam search, num_beams=4, length_penalty=1.0, no_repeat_ngram_size=3, early_stopping=True, max_len=256. Reasonable baseline.
- BUG: full config has eval_steps=5 + predict_with_generate=True over 6,686 val rows → beam-search generation every 5 steps = effectively non-terminating. Leftover from EXP-0. Push plan's eval_steps 5→300 into the FULL config (currently only in SMOKE). metric_for_best_model="eval_rouge1" needs generation at eval, so keep predict_with_generate=True, just sane interval.
- Train-eval decoding (beams=4, no length_penalty/no_repeat) ≠ final decoding (length_penalty + no_repeat) → best-checkpoint selection may not match how we actually generate. Align after tuning.
- ROUGE is recall-sensitive: tune length_penalty (1.0→1.5–2.0), add min_length (~20–30), num_beams 4→6 later, and per-language params (reference length differs by subset). High-value, low-effort once per-language val ROUGE exists.

#### Recommended Next Experiments
1. Fix offline run: delete `load_metric` import, push eval_steps 5→300 into full config, Internet OFF. (Blocks everything.)
2. ɛ/ɔ tokenizer coverage check (1 cell) — gates model-choice for Akan.
3. EXP-1 baseline on all 8 languages; read per-language val ROUGE to confirm Akan/Luganda are the floor.
4. Then: decoding tuning (length_penalty, per-language) + low-resource upsampling. Akan model swap only if step 2 shows UNK.

#### Rejected Ideas
- Carving Akan+Luganda into a separate standalone fine-tuned mT5: removes cross-lingual transfer, trains on too little data, and doesn't fix the (possible) ɛ/ɔ vocab problem anyway. Rejected in favor of joint training + targeted Akan model swap if needed.

---

### Research Session — 2026-06-04 (Model upgrade deep-dive: African language coverage)

#### Context
English-only regime + per-subset decoding tuning reached val ROUGE-1 ~0.33 overall (vs EXP-1b 0.21).
Decoding is now optimized. Next bottleneck is model capacity and language coverage.
mT5-large covers English/Swahili/Amharic but NOT Akan (Twi) or Luganda natively.
Need to identify the right base model before Phase 2 (adding low-resource languages).

#### Coverage Gap — What mT5 Cannot Fix

| Subset | mT5 pretraining | Implication |
|--------|----------------|-------------|
| Eng_* | ✅ mC4 English | Strong baseline |
| Swa_Ken | ✅ mC4 Swahili | Good transfer |
| Amh_Eth | ✅ mC4 Amharic | Good but data-scarce (1845 rows) |
| Aka_Gha | ❌ NOT in mC4 | Model learned Akan only from 4455 fine-tune rows |
| Lug_Uga | ❌ NOT in mC4 | Model learned Luganda only from 3383 fine-tune rows |

A bigger mT5 (XL, XXL) has the SAME coverage gap — it just has more capacity for languages already covered.

#### Model Comparison Table

| Model | HF ID | Params | Arch | Akan | Luganda | Swahili | Amharic | VRAM bf16 | Seq2Seq |
|-------|--------|--------|------|------|---------|---------|---------|-----------|---------|
| mT5-large | google/mt5-large | 1.2B | Enc-Dec | ❌ | ❌ | ✅ | ✅ | ~5GB | ✅ |
| mT5-XL | google/mt5-xl | 3.7B | Enc-Dec | ❌ | ❌ | ✅ | ✅ | ~15GB | ✅ |
| mT5-XXL | google/mt5-xxl | 13B | Enc-Dec | ❌ | ❌ | ✅ | ✅ | ~52GB | ✅ |
| **NLLB-200-1B** | facebook/nllb-200-1b | 1B | Enc-Dec | ✅ aka_Latn | ✅ lug_Latn | ✅ swh_Latn | ✅ amh_Ethi | **~4GB** | ✅ |
| **NLLB-200-1.3B** | facebook/nllb-200-distilled-1.3B | 1.3B | Enc-Dec | ✅ | ✅ | ✅ | ✅ | **~5.2GB** | ✅ |
| **NLLB-200-3.3B** | facebook/nllb-200-3.3B | 3.3B | Enc-Dec | ✅ | ✅ | ✅ | ✅ | **~13GB** | ✅ |
| Aya-101 | CohereForAI/aya-101 | 13B | Enc-Dec | ✅ Twi | ⚠️ partial | ✅ | ✅ | ~52GB | ✅ |
| MADLAD-400-3B | google/madlad-400-3b-mt | 3B | Enc-Dec | ✅ | ✅ | ✅ | ✅ | ~12GB | ✅ |
| BLOOMZ-7B | bigscience/bloomz-7b1 | 7B | **Decoder** | ⚠️ | ⚠️ | ✅ | ✅ | ~28GB | ⚠️ |
| ByT5-large | google/byt5-large | 3.6B | Enc-Dec | ✅ (bytes) | ✅ (bytes) | ✅ | ✅ | ~14GB | ✅ |
| AfroXLM-R | Davlan/afro-xlmr-large | 340M | **Encoder** | ✅ | ✅ | ✅ | ✅ | ~1.4GB | ❌ |

**Encoder-only models (AfroXLM-R, XLM-RoBERTa) CANNOT generate text — eliminated.**
**Decoder-only models (BLOOMZ, Aya Expanse, Mistral, LLaMA) require prompt-engineering overhead and are suboptimal for seq2seq QA — deprioritized.**

#### Winner: NLLB-200 Family

NLLB-200 (No Language Left Behind, Meta 2022) is trained on 54B parallel tokens across 200 languages including ALL 8 of our subsets. It uses a seq2seq encoder-decoder architecture (BART-style), making fine-tuning code near-identical to mT5.

**Why NLLB over mT5-XL:**
- mT5-XL (3.7B) has same coverage gap as mT5-large for Akan/Luganda — bigger but same blind spot
- NLLB-1.3B (1.3B) covers ALL languages AND is smaller than mT5-XL
- NLLB covers Akan natively: `aka_Latn` lang code, trained on actual Akan parallel data
- NLLB covers Luganda natively: `lug_Latn` lang code
- Training corpus: CCMatrix, Flores-101, WikiMatrix — higher quality than mC4 Common Crawl

**NLLB fine-tuning difference vs mT5:**
NLLB uses language codes (forced BOS token) to control target language.
The tokenizer takes `src_lang` and generation uses `forced_bos_token_id`.

```python
from transformers import NllbTokenizer, AutoModelForSeq2SeqLM

NLLB_LANG_CODES = {
    'Eng_Uga': 'eng_Latn', 'Eng_Gha': 'eng_Latn',
    'Eng_Ken': 'eng_Latn', 'Eng_Eth': 'eng_Latn',
    'Aka_Gha': 'aka_Latn',   # Akan/Twi
    'Lug_Uga': 'lug_Latn',   # Luganda
    'Swa_Ken': 'swh_Latn',   # Swahili
    'Amh_Eth': 'amh_Ethi',   # Amharic (Ethiopic script)
}

tokenizer = NllbTokenizer.from_pretrained('facebook/nllb-200-distilled-1.3B',
                                           src_lang='eng_Latn')
# For generation: set forced_bos_token_id = tokenizer.lang_code_to_id[target_lang]
```

**Recommended NLLB variant for Kaggle:**
- **RTX Pro 6000 (48GB)**: `facebook/nllb-200-3.3B` (13GB bf16) — best capacity
- **T4 (16GB)**: `facebook/nllb-200-distilled-1.3B` (5.2GB bf16) — fits comfortably
- **Any GPU**: Start with distilled-1.3B for speed; upgrade to 3.3B for final submission

#### ByT5 as Alternative

`google/byt5-large` (3.6B, 14GB bf16) is a strong alternative:
- Byte-level tokenizer = handles ɛ/ɔ (Akan), Ge'ez (Amharic), all scripts natively with ZERO vocab issues
- Same T5 architecture → identical fine-tuning code to mT5
- Drawback: ~2-3x slower inference (more tokens per word in byte representation)
- Use if NLLB coverage proves insufficient for Akan script tokens

#### Rejected Models

- **mT5-XL/XXL**: Same Akan/Luganda gap, just bigger. More VRAM for no gain on low-resource subsets.
- **Aya-101**: Too large (52GB bf16). Would need 4-bit QLoRA on Kaggle which complicates training. Defer to ensemble phase.
- **BLOOMZ**: Decoder-only. Awkward for seq2seq. Pass-through prompting is not fine-tuning — uses context window not gradient updates.
- **AfroXLM-R**: Encoder-only. Cannot generate text.
- **Masakhane/SERENGETI**: No official HuggingFace releases for generation tasks. Research artifacts only.
- **Helsinki-NLP Opus-MT**: Tiny translation-pair models (~43M). Too narrow for health QA.
- **Health-specific multilingual models**: None exist for these languages as of research date (2026-06-04).

#### Recommended Experiment Queue (model upgrade path)

```
EXP-R1: NLLB-200-distilled-1.3B, English-only regime (Phase 1 same as current)
  → Confirm NLLB outperforms mT5-large on English subsets before adding other languages
  → Same diagnostic pipeline (DIAG-1 to DIAG-4)

EXP-R2: NLLB-200-3.3B, full 8-language joint training (Phase 2)
  → Akan + Luganda now have native tokenization — key test
  → Upsampling: Amh_Eth x3, Lug_Uga x2, Aka_Gha x1.5
  → Per-language decoding params (same recipe as English tuning above)

EXP-R3 (if EXP-R2 plateaus): ByT5-large as alternative backbone
  → For Akan/Amharic specifically (script robustness)
  → Potentially ensemble with NLLB-200-3.3B via MBR

EXP-R4 (late-stage): Aya-101 with 4-bit QLoRA
  → Only if GPU allows (RTX Pro 6000 with QLoRA: ~15GB)
  → Strong instruction-following prior may help QA directly
```

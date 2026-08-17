# Experiment Tracker — ITU Multilingual Health QA

## Quick Comparison (sorted by LB score)

| # | Experiment | LB Score | R1-F1 | RLF1 | LLM Judge | Overall R1 (val) | Worst Lang | Status |
|---|-----------|----------|-------|------|-----------|-----------------|------------|--------|
| allsame | **Identical-columns: all 3 Target cols = ROUGE/copy answer (rule-compliant)** | **0.619392** | 0.6004 | 0.5192 | **0.789** | copy judges +0.095 over 14B | Eng_Gha (model) | ✅ **NEW BEST (LB-confirmed 2026-06-19, +0.0247)** |
| 3-aka | **Stage-3: Akan GT-translate-pivot dense + HistGBR ranker (Aka ROUGE cols only)** | 0.594718 | 0.6004 | 0.5192 | 0.6941 | Aka val R1 0.4015→0.4223 (ranker) | Swa_Ken (char copy) | ✅ Superseded (2026-06-19) |
| 3-lug | **Stage-3: Luganda translation-pivot dense top-1 copy (Lug ROUGE cols only)** | 0.591092 | 0.5947 | 0.5151 | 0.6941 | Lug val R1 0.5377→0.6433 (pivot) | Aka_Gha (char copy) | ✅ Superseded (2026-06-17) |
| 1b-sel | **Stage-1b: learned ranker selects dense top-3 (Eng_Eth/Ken/Uga ROUGE cols)** | 0.5831 | 0.5837 | 0.5045 | 0.6941 | 0.6510 wtd R1 / 0.5873 wtd RL (Eng-4) | Aka_Gha (copy) | ✅ Superseded (2026-06-15) |
| R1-dense | **Stage-1: BGE-M3 dense top-1 copy on Eng_Eth/Ken/Uga over the Stage-0 file** | 0.574257 | 0.5722 | 0.4921 | 0.6941 | 0.586 wtd R1 / 0.501 wtd RL (excl Amh) | Aka_Gha (copy) | ✅ Superseded (2026-06-13) |
| R0 | **Stage-0 retrieval: char top-1 copy, routing + τ-fallback (ROUGE cols), TargetLLM untouched** | 0.519238 | 0.5017 | 0.4139 | 0.6941 | 0.5213 wtd R1 / 0.4274 wtd RL (excl Amh) | Aka_Gha (copy) | ✅ Superseded (2026-06-12) |
| AQ14B+sun | **Merged: AQ14B (6) + Sunbird-32B (Lug) + mT5 0.27 (Aka)** | 0.425615 | 0.3872 | 0.2767 | 0.6922 | Lug val R1 0.226 (was ~0.10–0.19) | Aka_Gha (old mT5) | ✅ Superseded as ROUGE source (2026-06-12); still the live TargetLLM column |
| AQ14B+mT5 | **Merged: AQ14B (6 subsets) + mT5 0.27 (Aka/Lug)** | 0.416759 | 0.3812 | 0.2731 | 0.6718 | — | Aka/Lug (old mT5) | ✅ Superseded (2026-06-05) |
| AQ14B | AfriqueQwen-14B (Qwen3-14B + LoRA), 6 subsets only | (see merged) | — | — | — | 0.392 (6 subsets) / 0.497 (Eng only) | Amh_Eth (0.038) | 🟢 Trained subsets of the merged best |
| 5 | mT5 decoding+length fix (English-only) | **LB unconfirmed** | — | — | — | 0.333 (4 Eng subsets) | — (Eng only) | 🟡 Val only, English-only |
| 1b | 6-epoch joint mT5 baseline | 0.2788 | 0.2673 | 0.1871 | 0.4256 | 0.2126 | Amh_Eth (0.023) | ✅ Superseded |
| 1a | 3-epoch joint mT5 baseline | 0.2571 | 0.2377 | 0.1733 | 0.4039 | 0.1872 | Amh_Eth (0.014) | ✅ Done |
| 0 | NaN crash | — | — | — | — | — | — | ❌ fp16 NaN |

> ✅ **2026-06-12: Stage-0 retrieval submission LB-confirmed at 0.519238** — a +0.0936 jump over the
> 0.425615 merged file. ROUGE columns are now retrieval-copy (routed); TargetLLM is still the merged
> file's answers. Val→LB held almost exactly (val R1 0.5213 → LB R1F1 0.5017; val RL 0.4274 → 0.4139).

> 🏆 **LB-CONFIRMED 2026-06-19: 0.619392 — NEW BEST (+0.0247 over 0.594718), and RULE-COMPLIANT.**
> Collapsed all 3 Target columns to the single ROUGE/copy answer (`submissions/submission_best_identical_cols.csv`,
> built by `build_identical_cols_submission.py`). R1F1 0.6004 / RLF1 0.5192 held to 4dp; **Judge 0.6941 → 0.789
> (+0.0949)**. Weights 0.37/0.37/0.26 reproduce 0.619392 exactly. **Finding: copied real human answers judge FAR
> better than 14B-generated answers** — the long-held "don't put retrieval copy in TargetLLM (judge relevance
> risk)" assumption (Stage-0 "Not Doing") was WRONG; this was +0.095 free judge. Bonus: all-columns-identical is
> safe if the private LB enforces the stated format rule ("the 3 Target values should be identical"). Retrieval
> now serves **77.7% of test rows** (Aka/Eng_Eth/Eng_Uga/Eng_Ken/Lug 100%, Swa 85%); only **Eng_Gha (491,
> model-routed) + Amh (61, judge-only) + ~34 Swa low-sim fallbacks** remain model.
> **Implication: the RAFT judge lever is now likely dead** — it must beat 0.789, not 0.6941; verbose RAFT gens won't.
> English RAFT (`submission_raft_judge.csv`) built but should NOT be submitted against this base.
>
> ✅ **LB-CONFIRMED 2026-06-17: 0.594718 — NEW BEST (+0.0036 over 0.591092)** via the Akan GT-translate-pivot +
> HistGBR ranker. R1F1 0.5947→**0.6004** (+0.0057), RLF1 0.5151→**0.5192** (+0.0041), **Judge 0.6941 bit-identical
> (single variable held a 5th time)**. Val projected ~0.595; landed 0.594718 — val→LB offset held yet again.
> File `submissions/submission_aka_gha_ranker.csv` (built by `stage3_multiling/build_aka_ranker_submission.py`).
> Recipe recap: Google Translate beat NLLB-fp16 (0% Akan residue vs 12.4%); NB-A Akan val char 0.3863 |
> native-BGE 0.3872 | GT-pivot 0.4015; CPU HistGBR ranker over dense top-3 → R1 0.4015→0.4223 / RL 0.2274→0.2345.
> **Non-English retrieval lever now largely harvested** (Lug ✅, Aka ✅; Swa still on char copy — native-BGE no-pivot
> is the queued cheap win). Aka stretch: ans_centroid_sim (answer-embedding feature, needs Kaggle).
> **ACTIVE LEVER (2026-06-17): English RAFT** — `notebooks/english_raft/stage2_raft_train_english.ipynb` (built,
> unrun). Primary deliverable = English TargetLLM (judge) rebuild; secondary = Eng_Gha ROUGE swap if val R1 > 0.487.
> ⚠️ **Merge base updated: layer RAFT onto `submission_aka_gha_ranker.csv` (0.594718), NOT the 0.5831 file the
> notebook markdown still references.** Judge column is byte-identical across all best files, so the rebuild is a
> clean one-variable change on the current best.

> ✅ **LB-CONFIRMED 2026-06-15: 0.591092 — NEW BEST (+0.0080 over 0.5831)** via the Luganda translation pivot.
> R1F1 0.5837→**0.5947** (+0.0110), RLF1 0.5045→**0.5151** (+0.0106), **Judge 0.6941 bit-identical (single
> variable held a 4th time)**. Val projected ~0.594; landed 0.591 (val→LB offset held again). File
> `submissions/submission_lug_pivot.csv`. **NEXT: Akan** (same recipe, NLLB-3.3B translator — built & wired).
>
> Details of the run that produced it: NB-A ran on Kaggle. **Translation pivot WINS big on Luganda val (`decisions.json`):**
> char_R1 **0.5728** | native-BGE dense **0.4969** (worse than char — BGE's raw Luganda embeddings are weak) |
> **translation-pivot dense 0.6433** (chosen). Pivot beats same-corpus char by +0.0705, native by +0.146 —
> translating q→En and matching in BGE's strong English space is the lever.
> Built `submissions/submission_lug_pivot.csv` (local `build_lug_submission.py`, top-1 copy): swaps **only Lug
> TargetR1F1/RLF1** vs the 0.5831 best; TargetLLM + all non-Lug **byte-identical** (222/374 Lug rows changed).
> AUDIT PASSED. **Val projection vs the LIVE source** (Stage-0 char copy, R1 0.5377/RL 0.4994): pivot top-1
> **R1 0.6433 (+0.1056) / RL 0.6098 (+0.1104)** → rough LB **+0.011 → ~0.594** (judge flat). Submit to confirm;
> best stays **0.5831** until it lands. Follow-ups: Lug judge-column rebuild (real human answers), then Aka/Swa.

> 🔜 **QUEUED 2026-06-14 (Stage-3 RETRIEVAL DAY — notebooks built, not yet run):** port dense+ranker to the
> non-English ROUGE subsets (Aka/Lug/Swa = 41.8% of test rows, still on char copy) with corpus = **Train∪Val**,
> + NLLB-3.3B translate-pivot for Aka/Lug, + non-English Judge-column rebuild. 3 ready notebooks in
> `stage3_multiling/`. Est. +0.05–0.10 → realistic 0.64–0.68 (0.71 stretch). Plan: `current_plan.md`
> "DAY PLAN — 2026-06-14". Best stays **0.5831** until Submit #1 lands.

## Best LB-Confirmed Config
**Stage-0 retrieval submission** — `stage0_retrieval/outputs/outputs/outputs/submission_stage0_retrieval.csv`
(2618 rows, audit passed).
- **LB: 0.519238** | Rouge 1 F1: 0.5017 | Rouge LF1: 0.4139 | LLM Judge: 0.6941
- **+0.0936 over the prior 0.425615.** Judge ~flat (0.6922 → 0.6941, TargetLLM untouched) — the entire
  gain is the ROUGE columns, exactly as designed.
- Config (from `decisions.json`): char 3–5gram TF-IDF, **top-1 copy** (MBR consensus rejected), routing =
  retrieval everywhere except **Eng_Gha → model**; τ=0.4 low-sim model fallback for TargetR1F1, τ=0 (off)
  for TargetRLF1. Amh_Eth = model answers in all columns (judge-only subset).
- **PF-A CONFIRMED by this submission**: the 3 Target columns are scored by their own metrics — R1F1 and
  RLF1 moved independently to match their per-column val numbers while Judge stayed flat.

## Floor of the Current Best
With copy serving the ROUGE columns, the weak spots move to the **TargetLLM column** (still the old merged
answers: Aka_Gha = old mT5 0.27-era, Amh_Eth 34% truncated, Eng_Eth template echo, Eng_Uga dup answers)
and the **model-routed Eng_Gha** ROUGE cells. These are Stage 2's targets.

---

## STAGE-1b (Selection Lab): learned ranker beats top-1 — first to crack the oracle gap
**Date**: 2026-06-13 | **Status**: ✅ **LB-CONFIRMED 0.5831 — NEW BEST (+0.0088)**

### LB result (2026-06-13) ✅
| Metric | Stage-1b ranker | Stage-1 dense | Δ | val-projected |
|--------|------|------|------|------|
| **Overall LB** | **0.5831** | 0.574257 | **+0.0088** | 0.580–0.585 ✓ |
| Rouge 1 F1 | 0.5837 | 0.5722 | +0.0115 | +0.011 ✓ |
| Rouge LF1 | 0.5045 | 0.4921 | +0.0124 | +0.012 ✓ |
| LLM Judge | 0.6941 | 0.6941 | **±0.0000 (bit-identical — single-variable held, 3rd time)** |
- Weights 0.37/0.37/0.26 reproduce 0.5831 to 4 decimals — thrice-confirmed.
- val→LB offset held a **third** time: swap-subset Eng wtd gain +0.031 R1 × 37% test share = +0.0115
  R1F1 component, exactly as projected. The val harness is a trustworthy LB predictor for ROUGE swaps.
- LB leaders ≈ 0.72. Remaining gap ≈ **0.137**.


### The bet (recap)
LB-best 0.574257 copies the dense **top-1** neighbor (Eng-4 wtd val R1 0.6264). Oracle@3 = 0.7153 — a
~0.089 gap that is pure *selection*. Tested 7 reference-free selectors against top-1 on the 4 English
subsets; pre-registered adoption = beat top-1 by ≥ +0.005 wtd AND no subset drops > 0.01 (Eng_Gha
evaluated but never swapped — model-routed).

### Result — `ranker` wins both columns (oracle@3 sanity reproduced at 0.7153 ✓)
| Selector | wtd R1 | wtd RL | adoption |
|---|---|---|---|
| top1 (baseline) | 0.6264 | 0.5612 | — |
| mbr_rouge | 0.6108 | 0.5382 | ❌ −0.016 / drops 0.14 |
| mbr_dense | 0.6088 | 0.5399 | ❌ −0.018 / drops 0.15 |
| gap0.01 / gap0.02 | 0.6341 / 0.6345 | 0.5694 / 0.5692 | ✅ pass but weak (+0.008) |
| **ranker (HistGBR, 18k LSO train labels)** | **0.6510** | **0.5873** | ✅ **+0.0246 / +0.0261, worst drop 0.0059** |
| oracle@3 | 0.7153 | — | ceiling (not adoptable) |

- **Ranker captures ~28% of the R1 oracle gap** (0.0246 / 0.0889) — inside the pre-registered 25–50% band.
- **MBR lost again** (both flavors, ~0.14–0.19 subset drops) — consistent with Stage-0 on char candidates.
  Lesson reconfirmed: consensus is the wrong tool for this pool; **supervised selection is the right one.**
- Per-subset R1 (top1→ranker): Eng_Eth 0.5946→0.6328 (+0.038), Eng_Uga 0.7672→0.8039 (+0.037),
  Eng_Ken 0.7988→0.7929 (−0.006, near ceiling, oracle 0.874), Eng_Gha 0.3663→0.3763 (not swapped).
- Features: rank, dense_sim, char_sim, dense/char gap-to-best, q_gap01, ans_words, len_dev,
  ans_centroid_sim, **q_ans_sim** (question-embedding feature was ON — npy caches attached).

### Submission build (one-variable vs 0.574257)
- `submissions/submission_stage1b_ranker.csv` — 2618 rows, audit PASSED.
- Swapped **TargetR1F1/TargetRLF1 only**, **Eng_Eth/Eng_Ken/Eng_Uga only**. TargetLLM **byte-identical**;
  Eng_Gha + all non-English rows byte-identical. Correctness check: 1181 rank-0 picks matched the LB-best
  file exactly (0 mismatches) → same dense source confirmed.
- Genuine content changes: **201 cells TargetR1F1, 208 TargetRLF1** (rank>0 picks; others resolved to a
  byte-identical duplicate answer). Concentrated in Eng_Uga (171/744 R1) — where the val gain was largest.

### LB projection
Swap subsets ≈ 971/2618 test rows (≈37%); Eng-only weighted gain on swapped subsets ≈ +0.031 R1 / +0.034 RL
→ expected R1F1 component ~+0.011, RLF1 ~+0.012, Judge flat (TargetLLM untouched). **Projected LB ≈
0.580–0.585** (+0.005–0.010 over 0.574257). Clean single-variable read off the components.

### Decision after LB
- **LB up** → ranker selection is the new ROUGE-column default; remaining oracle gap (~0.064) needs a
  generative reader → strengthens the RAFT case (Stage 2).
- **LB flat/down** → val→LB offset broke for selection (autopsy: did the ranker overfit train LSO labels?);
  revert to 0.574257, top-1 stands.

### Outputs (brought back from Kaggle)
`stage1b_raft/outputs/`: `selection_decision.json`, `val_selection_results.csv`, `test_selected.csv`
(+ `labels_{train,val}.csv` recompute caches).

---

## STAGE-1 (Hybrid retrieval / dense): BGE-M3 dense top-1 DEMOLISHES char lexical on English
**Date**: 2026-06-12 | **Status**: ✅ **LB-CONFIRMED 0.574257 — NEW BEST (+0.0550)**

### LB result (2026-06-12) ✅
| Metric | Stage-1 dense | Stage-0 | Δ | val-projected |
|--------|------|------|------|------|
| **Overall LB** | **0.574257** | 0.519238 | **+0.0550** | ~0.57 ✓ |
| Rouge 1 F1 | 0.5722 | 0.5017 | +0.0705 | 0.586 (gap −0.014, same val→LB offset as Stage-0) |
| Rouge LF1 | 0.4921 | 0.4139 | +0.0782 | 0.501 (gap −0.009) |
| LLM Judge | 0.6941 | 0.6941 | **±0.0000 (bit-identical — single-variable design held)** |
- Component weights 0.37/0.37/0.26 reproduce 0.574257 to 6 decimals — now twice-confirmed.
- LB leaders ≈ 0.72 (user-reported). Remaining gap ≈ 0.146, split across: non-English ROUGE (dense not
  yet applied), Eng_Gha (model-routed, weakest cell), and the Judge column (0.6941, untouched since 06-09).

User-proposed hybrid engine (dense + lexical + RRF), built as `stage1_hybrid/run_stage1_hybrid_english.py`,
run on Kaggle (BGE-M3 encode), English subsets, within-subset retrieval. Arms: char (Stage-0 baseline,
exact replica), BM25, dense (BGE-M3, exact brute-force cosine — no FAISS needed at this scale),
RRF(dense+char), RRF(dense+char+BM25). Same pre-registered adoption rule as EXP-R0-1.

### Val top-1 copy results (`stage1_hybrid/outputs/stage1_val_results.csv`)
| Subset | n_val | char R1 | **dense R1** | dense RL | oracle@3 R1 (char→dense) | model R1/RL (routing ref) |
|---|---|---|---|---|---|---|
| Eng_Ken | 390 | 0.6257 | **0.7988** | 0.7702 | 0.738 → **0.874** | 0.4615 / 0.3588 |
| Eng_Uga | 1688 | 0.5751 | **0.7672** | 0.7329 | 0.733 → **0.877** | 0.4917 / 0.4051 |
| Eng_Eth | 564 | 0.5538 | **0.5946** | 0.5616 | 0.692 → **0.702** | 0.5441 / 0.4976 |
| Eng_Gha | 1104 | 0.3384 | 0.3663 | 0.2245 | 0.396 → 0.419 | **0.4567 / 0.2767 — model still wins** |
| **weighted** | 3746 | 0.5074 | **0.6264 (+0.119)** | 0.5612 (+0.128) | 0.628 → **0.7153** | — |

- **Pure dense beats both RRF fusions** (0.6264 vs rrf_dc 0.5753, rrf_dcb 0.5639-ish) — fusing in the
  weaker lexical arm dilutes, the same lesson as Stage-0's char+word RRF. BM25 failed criteria (+0.0016,
  worst drop 0.0152). **Winner: dense** (decision.json).
- Verification: weighted numbers recomputed from per-subset CSV ✓; **val→test dense-sim distributions
  match per subset** (p10/p50/p90, test ≈ val) so gains should transfer; spot-reads show real paraphrase
  captures (e.g. dense_sim 0.949 where char_sim was only 0.465). Mid-sim (~0.77) rows still have topic
  misses — the weak tail (fallback/RAFT territory).
- **Artifacts**: `stage1_hybrid/outputs/` — val results, decision.json, **neighbors_{train,val,test}.csv**
  (dense top-10, train is leave-self-out → direct RAFT PF-1 input), BGE-M3 embedding caches (.npy).

### Submission built (one variable vs live best)
`submissions/submission_stage1_dense_copy.csv`: TargetR1F1+TargetRLF1 on **Eng_Eth/Eng_Ken/Eng_Uga**
(971 rows) ← dense top-1 copied train answer (stub guard: <3-word answers skip to next rank, 1 row).
Eng_Gha stays model-routed; non-English + Amh_Eth + entire TargetLLM column byte-identical to the
0.519238 file. Audit PASSED (2618 rows, ID order, 0 empties, 0 unintended diffs).
- **Projection**: weighted val R1 0.5213 → ~0.586, RL 0.4274 → ~0.501 ⇒ LB ≈ **0.57** (vs 0.519238)
  using the implied 0.37/0.37/0.26 component weights (these weights reproduce 0.519238 exactly).
- **Success criterion**: LB > 0.519238 with Judge unchanged (±0.002). **Failure**: LB ≤ 0.519238 →
  autopsy which subset's val→test transfer broke (check per-component deltas first).

### Implications
- **RAFT bars rise**: if LB confirms, the "must beat" for Eng_Uga becomes 0.7672 / Eng_Ken 0.7988 —
  generation beating dense copy there is now unlikely; RAFT's ROUGE case narrows to **Eng_Gha**
  (+ judge column everywhere). Re-scope Stage 2 after the LB result.
- **Dense for non-English is the obvious next cheap win**: BGE-M3 is multilingual (Swahili strong;
  Luganda/Akan coverage unknown) — same evaluation costs one encode run. Aka_Gha copy (0.3843 char) is
  the weakest retrieval subset and has no model alternative.

---

## STAGE-0 (Retrieval): ✅ DONE — full run + LB confirmed, new best
**Date**: 2026-06-11 (run) / 2026-06-12 (LB) | **Status**: ✅ **LB 0.519238 — NEW BEST**

Implements the 2026-06-11 plan (EXP-R0-1..4): char-vs-hybrid lexical retrieval, top-k MBR consensus,
per-subset routing vs model outputs + low-sim tau fallback, per-column submission build
(TargetR1F1/RLF1 = retrieval, TargetLLM = untouched 0.425615 answers, Amh_Eth = model all columns).
All adoption criteria pre-registered and automated; decisions logged to `outputs/decisions.json`.

### Full-run results (`stage0_retrieval/outputs/outputs/outputs/decisions.json`; weighted = excl. Amh_Eth)
| Exp | Decision | Numbers |
|---|---|---|
| EXP-R0-1 hybrid retriever | **REJECTED** — keep char-only | weighted R1 −0.0171, worst subset −0.036 |
| EXP-R0-2 MBR consensus | **REJECTED** — top-1 copy wins both columns | top-1 weighted R1 0.4981 / RL 0.4150 |
| EXP-R0-3 routing + τ | Retrieval all subsets **except Eng_Gha → model**; τ=0.4 (R1) / τ=0 (RL) | weighted val R1 **0.5213** / RL **0.4274** |
| EXP-R0-4 build+audit | PASSED (2618 rows, ID order, 0 empties; 460 dup answers expected with kNN-copy) | — |

### Per-subset val tables (full run, recovered from console log 2026-06-12; local re-run reproduces identically)
| Subset | n_val | copy R1 | model R1 | routed R1 | copy RL | model RL | routed RL |
|---|---|---|---|---|---|---|---|
| Aka_Gha | 1114 | 0.3843 | — (no per-row preds) | **0.3843** | 0.2183 | — | **0.2183** |
| Eng_Eth | 564 | **0.5572** | 0.5441 | **0.5572** | **0.5263** | 0.4976 | **0.5263** |
| Eng_Gha | 1104 | 0.3384 | **0.4567** | **0.4567** | 0.2069 | **0.2767** | **0.2767** |
| Eng_Ken | 390 | **0.6257** | 0.4615 | **0.6257** | **0.5758** | 0.3588 | **0.5758** |
| Eng_Uga | 1688 | **0.5747** | 0.4917 | **0.5747** | **0.5183** | 0.4051 | **0.5183** |
| Lug_Uga | 846 | **0.5377** | 0.2260 (Sunbird) | **0.5377** | **0.4994** | 0.1512 | **0.4994** |
| Swa_Ken | 518 | **0.6085** | 0.3448 | **0.6085** | **0.5648** | 0.2281 | **0.5648** |
| weighted | 6224 | 0.4981 | — | **0.5191** (→0.5213 with τ=0.4) | 0.4150 | — | **0.4274** (τ=0) |

- ⚠️ **Eng_Eth routed to RETRIEVAL** — the plan's table assumed model 0.597 > copy 0.561, but under the
  Stage-0 harness the AQ14B preds rescore at **0.5441** (vs 0.597 in the original run-1 eval — different
  scoring path), and copy at 0.5572 wins. Generation survives only on Eng_Gha.
- τ sweep (R1): 0.3 → 0.5205, **0.4 → 0.5213** (adopted), 0.5 → 0.5145. (RL): 0.3 → 0.4284, only +0.001
  over τ=0's 0.4274 — under the +0.002 adoption bar, so τ=0 kept. Fallback worth ~+0.002 weighted — marginal.
- MBR consensus monotonically worse with k (R1: k1 0.4981 > k3 0.4849 > k5 0.4802 > k10 0.4720) —
  nearest-neighbor answers transfer near-verbatim; averaging dilutes.
- Aka_Gha had no per-row model val preds → retrieval with no fallback (noted in decisions.json).
- Full console log: `stage0_retrieval/outputs/full_run_console.log` (regenerated locally; off-machine
  log also recovered in chat 2026-06-12). Off-machine run: 923s total.

### LB result (2026-06-12) ✅
| Metric | Stage-0 | Prior best (0.4256 file) | Δ |
|--------|------|------|------|
| **Overall LB** | **0.519238** | 0.425615 | **+0.0936** |
| Rouge 1 F1 | 0.5017 | 0.3872 | +0.1145 |
| Rouge LF1 | 0.4139 | 0.2767 | +0.1372 |
| LLM Judge | 0.6941 | 0.6922 | +0.0019 (untouched column; noise) |

---

## Sunbird-32B (Luganda): beats mT5 — Luganda floor lifted
**Date**: 2026-06-09 | **Status**: 🟡 Val better than mT5; merged file built, LB not yet confirmed

Sunbird-32B (Sunbird AI, Qwen-based, CPT on Ugandan langs) LoRA fine-tuned on `Lug_Uga` only — the
model line targeting the Akan/Luganda coverage gap that AfriqueQwen-14B/mT5 left behind.

### Val ROUGE vs mT5 (same Lug_Uga val set, n=846)
| Metric | **Sunbird-32B** | mT5 EXP-1a (3ep) | mT5 EXP-1b (6ep) |
|--------|-----------------|------------------|------------------|
| rouge1 | **0.2260** | 0.1878 | 0.1025 |
| rouge2 | **0.0670** | 0.0515 | 0.0430 |
| rougeL | **0.1512** | 0.1307 | 0.0979 |

- Beats **both** mT5 checkpoints on every metric (+0.038 R1 vs the better mT5; +0.124 R1 vs EXP-1b).
- **Length pathology gone**: gen/ref median 0.97 (ref 68w, gen 64w), 0 empty/1-word preds, only 0.5% RL=0.
- Luganda is **Latin script → ROUGE is meaningful** (no Ge'ez artifact), so the val gain should carry to LB.
- File: `notebook_ouptuts/sun_bird_output/sunbird_luganda.csv` (val), `submission_lug_uga.csv` (test, 374 rows).

### Merge (built, audited clean)
`submissions/submission_merged_AQ14B+sunbird-lug.csv` (2618 rows) = the prior-best merged file with its 374
old-mT5 Lug_Uga rows **replaced** by Sunbird test preds. Audit: exact 374-ID match to the Lug_Uga test
slice, row order preserved, 0 empties, 0 stubs, gen words median 61 (min 16, max 177).
**✅ LB-CONFIRMED 2026-06-09: 0.425615** (R1F1 0.3872, RLF1 0.2767, LLM Judge 0.6922) — **+0.0089 over
0.416759**. LLM Judge drove most of the gain (+0.020), confirming Sunbird's Luganda answers are
semantically stronger, not just lexically. The val→LB prediction held.

---

## Sunflower-32B (Luganda): Pre-run Tokenization Audit
**Date**: 2026-06-08 | **Status**: 🟡 Config fix identified, not yet trained/submitted

New model targeting the Akan/Luganda coverage gap: **Sunflower-32B** (Sunbird AI, Qwen-based, CPT on
Ugandan langs; vocab 151669). LoRA, `Lug_Uga`-only (notebook `sunflower32b_luganda`). Audited the
generation caps + `MAX_SEQ_LEN` against the real tokenizer **before** committing GPU to a run.

### Finding: Luganda fragments at **3.30 tokens/word** (~3× English)
Every token budget set "in words" is ~3× too small. Reference answers (Train n=3383):
ANSWER tokens median **219** / p90 **508** / p99 **719** / max **1128**; FULL seq median 267 / p99 766.

### Two config bugs found
| Setting | Was | Problem | → Fix |
|---|---|---|---|
| `max_new_tokens` | 256 | **Truncates 43% of references** mid-answer (448→15%, 512→9%) | **512** (free, inference-only) |
| `MAX_SEQ_LEN` | 512 | **14.2% of train answers cut + forced EOS** → teaches early-stop (median 66 tok lost, max 676). Baked into weights. | **768** (fits p99=766; needs retrain) |
| `min_new_tokens` | 40 | Fine — over-gens only ~3% (p5≈44–48) | leave ~40–48 |

**Priority:** 🔴 `MAX_SEQ_LEN` 512→768 first (retrain — fixes corrupted training signal, prime suspect for
under-generation), then 🟠 `max_new_tokens` 256→512. See `research_notes.md` 2026-06-08.

---

## AQ14B: AfriqueQwen-14B (Qwen3-14B-Base + LoRA)
**Date**: ~2026-06-04 | **Status**: 🟡 Val-only, LB unconfirmed | **Backfilled**: 2026-06-05

### Config (as recovered)
| Parameter | Value |
|-----------|-------|
| backbone | `McGill-NLP/AfriqueQwen-14B` = Qwen3-14B-Base + 26B-token CPT (decoder-only causal LM) |
| method | LoRA (r=16, α=32, dropout=0.05, targets q/k/v/o/gate/up/down_proj) |
| optimizer / lr | adamw_torch / **1e-4** (LoRA lr, higher than full-FT 2e-5) |
| precision / batch | bf16, eff batch 8 (bs 2 × accum 4), grad checkpointing, completion-only labels |
| epochs | ~2.3 (3200+ steps; eval every 200) |
| final train loss | ~0.26 (still falling) |
| final eval_loss | ~0.74 (plateaued from ~step 2400) |
| subsets trained | 6 (4 Eng + Swa_Ken + Amh_Eth) — Aka_Gha/Lug_Uga **not covered by the model** |
| artifacts | `notebooks/notebook_ouptuts/afrique-14B-run1/` (val_results, training_log, submission_trained_subsets) |

### Val ROUGE by Language (`afrique-14B-run1/val_results.csv`)
| Subset | rouge1 | rouge2 | rougeL | n | gen/ref ratio |
|--------|--------|--------|--------|------|------|
| Eng_Eth | 0.5969 | 0.4475 | 0.5510 | 564 | 0.95 |
| Eng_Uga | 0.4864 | 0.3283 | 0.3962 | 1688 | 1.15 |
| Eng_Gha | 0.4555 | 0.1672 | 0.2756 | 1104 | 1.13 |
| Eng_Ken | 0.4470 | 0.2521 | 0.3334 | 390 | 1.30 |
| Swa_Ken | 0.3305 | 0.1118 | 0.2162 | 518 | 0.82 |
| Amh_Eth | **0.0380** | 0.0124 | 0.0376 | 462 | 0.75 |
| Aka_Gha | — | — | — | — | not trained/evaluated |
| Lug_Uga | — | — | — | — | not trained/evaluated |

- Mean R1 (6 subsets) ≈ **0.392**; English-only mean ≈ **0.497** — roughly +0.20 R1 over mT5 on English.
- ~~Amharic still the floor (0.038) even at 14B — data-scarcity problem.~~ **❌ CORRECTED 2026-06-05:**
  Amharic 0.038 is a **`rouge-score` metric artifact**, NOT a model/data failure. The scorer strips Ge'ez,
  so a *perfect* Amharic answer scores ROUGE ≈ 0 (verified: identical Amharic → R1 0.0; the 0.038 is leaked
  Latin acronyms only). **Amharic R1/RL ≈ 0 for every competitor.** The 6-subset 0.392 mean is therefore
  dragged by an unwinnable subset — the *English-only* 0.497 is the meaningful number. Amharic's only
  winnable signal is the LLM-Judge (0.26). Do NOT chase Amharic ROUGE via upsampling/coverage. See
  `research_notes.md` 2026-06-05 ("Amharic floor is a ROUGE metric artifact").

### Test Submission Audit (`submission_trained_subsets.csv`, 2026-06-05)
1752 rows / 6 subsets. Verdict: **structurally clean, safe to merge.**
- Coverage: Amh_Eth 61, Eng_Eth 60, Eng_Gha 491, Eng_Ken 167, Eng_Uga 744, Swa_Ken 229.
- Integrity: all IDs valid test IDs, 0 duplicates, 0 empty cells, 0 special-token leaks, format matches SampleSubmission.
- Merge math: missing 866 rows = Aka_Gha (492) + Lug_Uga (374), all present in `submission_(2)_0.27.csv` → exact 2618.
- Faults (non-blocking, fixable):
  - **Eng_Eth template echo**: 50/60 rows start `"This is a question about, X. Yes. …"` (input template leaked).
  - **Eng_Uga mode collapse**: 685/744 unique; one Herpes/HSV answer ×7; 90 duplicate rows.
  - **Amharic truncation**: 21/61 (34%) end mid-sentence (gen/ref 0.75); a few 1-word answers (`ቂጥኝ`).
  - 1 Eng_Uga row leaks literal `question:` and fabricates a follow-up question.
  - All 3 Target columns identical (1752/1752) — matches prior subs; missed per-metric optimization.

### Merged Submission LB Result (2026-06-05) ✅
Merged file `submissions/submission_merged_AQ14B+mT5_0.27.csv` scored on the leaderboard:
| Metric | Merged AQ14B+mT5 | EXP-1b (prev best) | Δ |
|--------|------|------|------|
| **Overall LB** | **0.416759** | 0.278784 | **+0.138** |
| Rouge 1 F1 | 0.3812 | 0.2673 | +0.114 |
| Rouge LF1 | 0.2731 | 0.1871 | +0.086 |
| LLM Judge | 0.6718 | 0.4256 | +0.246 |

LLM Judge drove the biggest gain (+0.25) — the 14B model's answers are far more semantically on-target.

### Open Items
- ✅ LB confirmed (0.416759) — new best, EXP-1b superseded.
- Aka_Gha + Lug_Uga still served by old mT5 0.27 outputs (AfriqueQwen doesn't cover them) — the merged file's floor and top next target.
- Quality fixes for the next AQ14B run: strip Eng_Eth template echo, raise Amharic `max_new_tokens` (34% truncated), re-tune over-generating Eng_Ken (gen/ref 1.30), reduce Eng_Uga repetition.

---

## EXP-5: mT5 Decoding + Length Fix (English-only validation)
**Date**: ~2026-06-04 | **Status**: 🟡 Val-only, LB unconfirmed | **Backfilled**: 2026-06-05

### What Changed vs EXP-1b
Applied the length controls that fixed the under-generation root cause (gen/ref ratio ~0.3 → ~1.0):
`min_new_tokens`, `early_stopping=False`, per-subset `length_penalty`. Validated **English-only**.

### Val ROUGE by Language (`src/val_results.csv`)
| Subset | rouge1 | rouge2 | rougeL | n | gen/ref ratio |
|--------|--------|--------|--------|------|------|
| Eng_Gha | 0.3827 | 0.1591 | 0.2536 | 1104 | 1.17 |
| Eng_Eth | 0.3429 | 0.1885 | 0.3025 | 564 | 0.91 |
| Eng_Ken | 0.3048 | 0.0850 | 0.1785 | 390 | 1.17 |
| Eng_Uga | 0.3004 | 0.0954 | 0.1714 | 1688 | 1.29 |

- Mean R1 over 4 English subsets ≈ **0.333** (vs EXP-1b's English subsets ~0.27–0.31, and 0.21 overall).
- gen/ref ratio now ~0.9–1.3 — the under-generation cap is removed. Confirms length was the lever.
- **Caveat**: English-only — does not include Akan/Luganda/Swahili/Amharic, so not comparable to EXP-1b overall.

---

## Detailed Experiment Logs

---

## EXP-1b: 6-Epoch Joint Baseline
**Date**: 2026-05-31 | **Status**: ✅ Done | **LB**: 0.278784

### Config
| Parameter | Value |
|-----------|-------|
| model | google/mt5-large |
| epochs | 6 |
| steps/epoch | ~497 |
| bf16 | True |
| fp16 | False |
| eval_steps | 300 |

### LB Score
| Metric | Score |
|--------|-------|
| **Overall LB** | **0.278784** |
| Rouge LF1 | 0.1871 |
| LLM Judge | 0.4256 |
| Rouge 1 F1 | 0.2673 |

### Val ROUGE by Epoch (overall)
| Epoch | Step | eval_loss | rouge1 | rouge2 | rougeL |
|-------|------|-----------|--------|--------|--------|
| 1 | 497 | 6.2242 | 0.0889 | 0.0237 | 0.0729 |
| 2 | 994 | 2.0459 | 0.1720 | 0.0647 | 0.1466 |
| 3 | 1491 | 1.8690 | 0.1971 | 0.0786 | 0.1638 |
| 4 | 1988 | 1.7903 | 0.2051 | 0.0812 | 0.1693 |
| 5 | 2485 | 1.7476 | 0.2118 | 0.0838 | 0.1737 |
| **6** | **2982** | **1.7358** | **0.2126** | **0.0845** | **0.1741** |

### Final Epoch Val ROUGE by Language
| Subset | rouge1 | rouge2 | rougeL | Notes |
|--------|--------|--------|--------|-------|
| Aka_Gha | 0.3218 | 0.1309 | 0.2553 | Good |
| Amh_Eth | **0.0234** | **0.0019** | **0.0227** | ⚠️ Critical floor |
| Eng_Eth | 0.3051 | 0.1834 | 0.2792 | Best English |
| Eng_Gha | 0.2686 | 0.1202 | 0.2219 | |
| Eng_Ken | 0.1889 | 0.0452 | 0.1380 | |
| Eng_Uga | 0.1892 | 0.0559 | 0.1432 | |
| Lug_Uga | 0.1025 | 0.0430 | 0.0979 | Low |
| Swa_Ken | 0.2008 | 0.0648 | 0.1706 | |

### Observations
- Loss still declining at epoch 6 (1.74) — not saturated, more epochs may help
- Amharic nearly zero — extreme low-resource problem (1845 train samples)
- Akan surprisingly strong despite being "uncovered" (PF-2 confirmed ɛ/ɔ are lossless in mT5)
- LLM Judge (0.4256) much higher than ROUGE — model writes semantically relevant content but lexically different from references

---

## EXP-1a: 3-Epoch Joint Baseline
**Date**: 2026-05-31 | **Status**: ✅ Done | **LB**: 0.257084

### Config
| Parameter | Value |
|-----------|-------|
| model | google/mt5-large |
| epochs | 3 |
| steps/epoch | ~746 |
| bf16 | True |
| fp16 | False |

### LB Score
| Metric | Score |
|--------|-------|
| **Overall LB** | **0.257084** |
| Rouge LF1 | 0.1733 |
| LLM Judge | 0.4039 |
| Rouge 1 F1 | 0.2377 |

### Val ROUGE by Epoch (overall)
| Epoch | Step | eval_loss | rouge1 | rouge2 | rougeL |
|-------|------|-----------|--------|--------|--------|
| 1 | 746 | 2.4547 | 0.1305 | 0.0420 | 0.1160 |
| 2 | 1492 | 2.0019 | 0.1789 | 0.0688 | 0.1512 |
| **3** | **2238** | **1.9369** | **0.1872** | **0.0725** | **0.1575** |

### Final Epoch Val ROUGE by Language (full subset breakdown)
| Subset | rouge1 | rouge2 | rougeL | n_samples |
|--------|--------|--------|--------|-----------|
| Aka_Gha | 0.3647 | 0.1596 | 0.2437 | 1114 |
| Amh_Eth | **0.0143** | **0.0011** | **0.0143** | 462 |
| Eng_Eth | 0.3260 | 0.1760 | 0.2860 | 564 |
| Eng_Gha | 0.3273 | 0.1743 | 0.2518 | 1104 |
| Eng_Ken | 0.1905 | 0.0489 | 0.1367 | 390 |
| Eng_Uga | 0.1901 | 0.0632 | 0.1405 | 1688 |
| Lug_Uga | 0.1878 | 0.0515 | 0.1307 | 846 |
| Swa_Ken | 0.2288 | 0.0806 | 0.1668 | 518 |

### Observations
- Benchmark for further improvements — clearly worse than 6 epochs
- Akan higher at 3ep (0.3647) than 6ep (0.3218) on val — possible slight overfitting on Akan at longer training

---

## EXP-0: Initial Run (NaN crash)
**Date**: 2025-05-23 | **Status**: ❌ Failed

### Config
| Parameter | Value |
|-----------|-------|
| model | google/mt5-large |
| learning_rate | 3e-5 |
| batch_size | 100 (no grad accum) |
| epochs | 1 |
| warmup_steps | 30 |
| fp16 | True ← ROOT CAUSE |
| bf16 | False |
| eval_steps | 5 |

### Failure
- **Symptom**: Train and validation loss both NaN from the start
- **Root cause**: mT5 + fp16 = guaranteed NaN overflow
- **Fix**: fp16=False, bf16=True

### Lesson
NEVER use fp16 with mT5. Always bf16.

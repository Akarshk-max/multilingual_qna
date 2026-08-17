# Current Experiment Plan

## Experiment Plan — 2026-06-20 (ENG_GHA GENERATION REBUILD: MBR decoding + length fix — the one subset retrieval can't touch)

> ⚡ **ACTIVE.** Live best = `submissions/submission_swa_identical_on_619.csv`, **LB-CONFIRMED 0.64484**
> (R1F1 0.6292, RLF1 0.5518, Judge 0.7995). Leaders ≈ 0.72; gap ≈ 0.075.
> **Scope: Eng_Gha (English–Ghana) ONLY** (user-confirmed 2026-06-20).
> **Session config (confirmed):** both arms run for separate attribution; standard ~3h GPU; **N=8** MBR
> samples; val = **seeded 300-row Eng_Gha slice**; full **491-row** test.

### Why Eng_Gha, and why generation (not more retrieval)
Eng_Gha is the **only** English subset still served by the **AfriqueQwen-14B model**, because copy/retrieval
is mathematically capped below it here:

| Eng_Gha source | val R1 | val RL |
|---|---|---|
| char-copy (Stage-0) | 0.3384 | 0.2069 |
| dense BGE-M3 copy (Stage-1) | 0.3663 | 0.2245 |
| **dense oracle@3 (ceiling)** | **0.419** | — |
| **AfriqueQwen-14B model ← CURRENT LB SOURCE** | **0.4567** | **0.2767** |

**Deduction (settled): retrieval is a dead end on Eng_Gha** — oracle@3 0.419 < model 0.457; the corpus has no
near-duplicate answers to copy (least-duplicated subset). The model already beats the retrieval ceiling, so
**Eng_Gha is a generation subset**. Two diagnostics say the win is in *decoding quality*, not the model:
1. **R1≫RL gap (0.457 vs 0.277, −0.18)** — right words, broken structure → padded/reordered output. RL 0.2767
   is the **softest target on the whole board.**
2. **length-distribution mismatch** (refined by PF-1 below — NOT a simple "too long" story).
Prior **English RAFT failed for exactly this reason** (stop-token/length runaway, no anti-paraphrase control) —
an execution bug, not a refutation of generation. This plan attacks the length-distribution mismatch directly.

### ✅ PF-1 DONE (2026-06-20, local word audit; exact tokens reconfirmed in-notebook) — the diagnosis sharpened
Eng_Gha REFERENCE answers (Train+Val, n=5547) span a **wide** length range; current AQ14B GENS are **compressed**:

| pctile | ref words | gen words |
|---|---|---|
| p10 | **38** | **66** |
| p25 | 51 | 71 |
| p50 | 70 | 80 |
| p75 | 94 | 92 |
| p95 | 138 | 124 |
| mean | 75 | 84 |

- **Overall over-gen is MILD** (median ratio 1.13, mean 1.10); only **2.2% of gens exceed p95 ref**. So a
  `max_new_tokens` cap fixes almost nothing — the top barely binds. My original "trim the top" framing was wrong.
- **The real fault is the SHORT end**: refs go down to 38 words (p10), but gens **floor at ~66 words** and never
  go shorter. The model can't produce the short answers ~25–40% of references want → it **pads short-ref rows**,
  which spares R1 (unigram overlap) but **wrecks RougeL** (sequence) → exactly the 0.457/0.277 gap.
- **Smoking gun**: the AQ14B decoding `min_new_tokens` is an **mT5 hand-me-down (~70–84)**, tuned for mT5
  *under*-generation. On Qwen it acts as an artificial floor (~66-word p10 ≈ that floor) that *forces* over-gen
  on every short-reference row. **The single biggest free lever is LOWERING/removing `min_new_tokens`**, not
  capping the top. `max_new_tokens` should stay generous (~p99 ref ≈ 234 tok) so genuinely long answers aren't cut.

> ⚠️ **Don't confuse two different "MBR"s.** MBR-over-*retrieval* (selecting among retrieved human answers)
> LOST 3× (Stage-0, Stage-1b). This is **MBR-over-*decoding*** — selecting among the model's OWN sampled
> generations to cancel sampling variance and pick the consensus phrasing. Different mechanism, untested here.

### Baseline Reference (fixed comparator for every arm)
- **Best experiment**: identical-cols + Swa pivot — **LB 0.64484** (R1F1 0.6292, RLF1 0.5518, Judge 0.7995).
- **Eng_Gha bar to beat (val, n=1104)**: **R1 0.4567 / RL 0.2767** (current AQ14B model gens). Large val set →
  noise margin ~0.01 (not the 0.03 used on 150-row slices). **Prioritise RL** — it's the soft, broken metric.
- **Eval**: same `src/data/Val.csv` Eng_Gha slice, official `rouge_score` (stemmer ON), gen/ref length logged.

### Pre-flight (local CPU — before any GPU)
- [x] **PF-1 — Eng_Gha length audit** ✅ DONE (see boxed finding above). Result drives EXP-G1 params: the lever
  is **`min_new_tokens` DOWN (kill the mT5-era ~70–84 floor)** + `length_penalty` ≤ 0.8, with `max_new_tokens`
  kept generous. NOT a top-end cap. Recommended Eng_Gha caps: `min_new_tokens` ≈ **0–40 tok** (release the floor;
  let p10 short answers happen), `max_new_tokens` ≈ **240 tok** (~p99 ref), `length_penalty` **0.7–0.8**.
- [x] **PF-2 — AQ14B offline-load recipe confirmed** ✅ DONE. Source = `notebooks/lora-reoading-and-mbr.ipynb`
  (already has working MBR decode + offline load). Attachments: notebook `notebooke271bd7bb2` (LoRA adapter),
  datasets `part-2-data` + `afriquelm-model` (base shards), competition CSVs. **Current Eng_Gha decode floor
  quantified**: `min_new_tokens=80, length_penalty=1.2, max_new_tokens=256` (MBR nb) — confirms PF-1's smoking
  gun; both push longer. The MBR sampler strips `length_penalty`/`num_beams` (sampling), so G1's length-fix
  needs a separate beam-decode fn (added).

### ✅ NOTEBOOK BUILT (2026-06-20): `notebooks/eng_gha_mbr_generation.ipynb` (builder `build_eng_gha_mbr_notebook.py`)
14 cells, all parse. Reuses offline-load + dataset-build + ROUGE/MBR utilities **verbatim** from the MBR
notebook. **3 arms on ONE seeded 300-row Eng_Gha val slice** (identical rows → clean attribution): `A0 baseline`
(reproduces live 0.4567/0.2767), `G1 lenfix` (min 80→8, lp 1.2→0.75, max 240), `G2 MBR` (K=8, temp 0.85, top_p
0.92, **(R1+RL)/2 consensus** → one rule-compliant answer). Pre-registered adopt: RL ≥ 0.2767+0.01, no R1 drop.
Winner → full 491-row test → `eng_gha_test_predictions.csv`. Test count asserted 491 ✓, val 1104 (slice 300) ✓.

### The notebook (ONE Kaggle GPU session, Eng_Gha only) — two arms, clean attribution
Build `notebooks/eng_gha_mbr_generation.ipynb`. Both arms share the same sampling pass, so we attribute
length-fix vs MBR **within one run** (no extra session):

#### EXP-G1: Length-released single decode (isolates the length lever — PF-1-corrected)
- **Hypothesis**: the model is forced over-long on short-reference rows by an mT5-era `min_new_tokens` floor;
  **releasing the floor** lets it match short references, recovering RougeL (which padding wrecks) with no R1 loss.
- **Change (one variable vs baseline)**: decoding only — **`min_new_tokens` ~70–84 → 0–40** (the actual fix),
  `length_penalty` 1.0 → **0.7–0.8**, `max_new_tokens` → **~240 tok** (~p99 ref; stays generous, NOT a tight cap),
  `early_stopping=True`, beam search. Same model, adapter, prompt. **Fix the batch-subset kwargs bug** (single
  subset now → trivially correct).
- **Success**: val RL > 0.2867 (0.2767+0.01) AND R1 ≥ 0.4567 (no R1 regression). Log gen-length p10/p50 — expect
  p10 to drop from ~66w toward the ref's ~38w if the floor was the culprit.
- **Failure**: RL ≤ 0.2867 → length-distribution wasn't the lever; lean on EXP-G2 / re-read 20 gens.

#### EXP-G2: MBR decoding over length-fixed samples (the requested method)
- **Hypothesis**: sampling N candidates and picking the **consensus** (max mean pairwise ROUGE) cancels the
  per-sample rambling that a single decode keeps; the modal phrasing tracks the reference better.
- **Change (one variable vs EXP-G1)**: replace single decode with **N-sample MBR**. Sampling `temperature≈0.8`,
  `top_p≈0.9`, **N=8** candidates per row, each under the EXP-G1 length caps. Utility = ROUGE; pick
  `argmax_i mean_j ROUGE(cand_i, cand_j)`. **Rule-compliant single answer per row**: utility = **0.5·R1+0.5·RL**
  (we need ONE answer for all 3 identical columns — can't split R1/RL columns or we'd break the 0.7995 judge).
  Sweep N∈{4,8} if time; report MBR vs G1 vs baseline.
- **Success**: val (R1, RL) beats **both** EXP-G1 and the 0.4567/0.2767 baseline by ≥ +0.01 on RL, no R1 drop.
- **Failure**: MBR ≤ EXP-G1 → consensus-decoding doesn't help (same lesson as MBR-over-retrieval); ship G1 if it won.

### EXP-G3: Build + audit + submit (CPU, after the session)
- Take the winning arm's **Eng_Gha test gens (491 rows)**. Build `submission_eng_gha_<arm>.csv` from the
  **0.64484 best**: set **all 3 columns identical** = the chosen Eng_Gha answer for the 491 Eng_Gha test rows;
  every non-Eng_Gha row **byte-identical** (Swa/Lug/Aka/English/Amh untouched → R1F1/RLF1/Judge on those frozen).
- **Audit**: 2618 rows, ID order == SampleSubmission, 0 empty, all-3-cols-identical on every row, exactly 491
  Eng_Gha rows changed, 0 cells changed outside Eng_Gha, spot-read 5 gens (length sane, English, on-topic).
- **Success**: LB > 0.64484. **Failure**: LB ≤ 0.64484 → revert; autopsy per-component (did RL move as val said?).

### Estimated time / budget
- PF-1/PF-2: ~30 min local. Notebook: ~2–3 h GPU (≈791 rows × 8 samples on 14B; cut val to a seeded 300-row
  slice if over budget, keep full 491 test). Build+submit: ~45 min. **Costs 1 submission.**

### Decision Tree
```
PF-1 shows refs SHORTER than gens (ratio>1)   → length fix is well-motivated; proceed
EXP-G1 lifts RL alone                          → length was the lever; MBR is bonus
EXP-G2 > G1                                     → MBR-decoding earns its keep; ship MBR
EXP-G2 ≤ G1 but G1 > baseline                  → ship G1 (length-only); log MBR-decoding as "no help here"
both ≤ baseline                                → generation-tuning exhausted on Eng_Gha; model itself is the cap
                                                 → next lever is a different/stronger generator, not decoding
LB confirms                                     → Eng_Gha banked; remaining gap is the Judge column + leaders' edge
```

### Not Doing (and why)
- **More dense/char retrieval-COPY on Eng_Gha** — oracle 0.419 < model 0.457; mathematically capped. Settled.
- **Splitting R1/RL into different columns** — would break the all-identical rule that earns the 0.7995 judge.
- **Touching any other subset** — one-variable discipline; Eng_Gha is 491 rows (19% of test), enough leverage.
- **A full RAFT retrain this session** — bigger swing, one no-retry 9h slot; only if decoding fixes prove length
  is the lever but plateau below target. Decoding-only is the cheap test of the exact hypothesis first.
- **Amharic / non-English** — out of scope.

---

## 🎯 DAY PLAN — 2026-06-14 (RETRIEVAL DAY: non-English dense + translation-RAG + train∪val corpus → push for 0.71)

> **Goal**: from LB 0.5831 toward **0.71+**. **Honest projection**: realistic landing **0.64–0.68** in one day;
> **0.70+ is the stretch** and needs the corpus-duplication effect to overperform. 0.71 may spill into a 2nd
> submission day (English-RAFT Judge run, deferred to overnight). We aim for 0.71 and bank whatever we get.

### Why today flips to retrieval (the score math)
LB = 0.37·R1F1 + 0.37·RLF1 + 0.26·Judge (reproduces every past LB to ≤4 dp).
Current: R1F1 0.5837, RLF1 0.5045, Judge 0.6941 = 0.5831.
**Decisive fact**: **non-English (Aka 492 + Lug 374 + Swa 229 = 1,095 test rows = 41.8%) is STILL served by
char top-1 copy** (Stage-0), the weakest retriever. English (55.8%) already has dense+ranker; Amh (2%) is
judge-only. The single biggest lever left is porting the proven dense+ranker recipe to those 1,095 rows.
The English RAFT session (yesterday's prep) is DEFERRED — its upside (Eng_Gha + Judge) is small vs this.

### The four levers + per-lever LB estimate
| # | Lever | What | Est. LB gain |
|---|---|---|---|
| 1 | **Non-Eng dense + ranker** | BGE-M3 within-subset for Aka/Lug/Swa, then HistGBR select top-3 (reuse Stage-1b) | **+0.025 – 0.045** |
| 2 | **train∪val retrieval corpus** | retrieve test from train+val (not train only); +15–25% pool, test near-twins in val | **+0.010 – 0.025** |
| 3 | **Translation-pivot RAG (Aka/Lug)** | NLLB-3.3B q→English, embed in BGE strong space, copy NATIVE answer — only if it beats native dense on val | **+0.005 – 0.015** |
| 4 | **Judge column rebuild (non-Eng)** | TargetLLM Aka/Lug still old-mT5/merged junk → swap in real retrieved human answers | **+0.013 – 0.023** |
| | **TOTAL (compounded)** | | **≈ +0.05 – 0.10 → 0.63–0.68; 0.70+ if corpus/dup overperforms** |

### Translation + RAG recipe for low-resource (FINALIZED 2026-06-14 — per-language translator, web-researched)
> Key reframe: we translate the **QUESTION ONLY** (xx→eng), to put it in BGE's strong English space; we copy the
> matched row's **NATIVE answer**. Test set is fixed → translation is a **one-time OFFLINE precompute** (translate
> train∪val∪test questions once, cache to CSV/Kaggle dataset), never in the scoring loop. Translator only needs to
> be good enough to *improve the match*, val-gated — not publication-quality MT.
- **Luganda → `Sunbird/translate-nllb-1.3b-salt`** (specialist: NLLB-1.3B fine-tuned on SALT; language + HEALTH
  domain match; same org as our Luganda gen model). `lug_Latn → eng_Latn`. User decision: specialist > unified.
- **Akan → `facebook/nllb-200-3.3B`** (`aka_Latn`). No downloadable specialist exists: GhanaNLP/Khaya is
  API+datasets only (their HF "models" are fill-mask BERTs, no seq2seq weights). User decision: NLLB-only today;
  Khaya-API-precompute A/B and an aka→en NLLB fine-tune (GhanaNLP 25k + michsethowusu synthetic Twi-Eng) are
  deferred stretch levers if Akan val stays flat.
- **Swahili → NATIVE BGE-M3, NO translation** (Swahili is high-resource in both NLLB and BGE; embedder bias is
  mild here). NLLB `swh_Latn` only as backup if native dense loses on val.
- **Amharic → no translation** (ROUGE structurally ~0, Ge'ez stripped; judge-only, 2% of rows — out of scope).
- **Adoption gate (per subset, one variable):** translation-pivot adopted iff val R1 ≥ native-BGE-dense + 0.005,
  no subset drop. Translation improves the *match*, never the answer; native answers stay native.
- **Pipeline (per low-resource subset, Aka & Lug — Swa tests native BGE first):**
  1. NLLB translate every question (train∪val∪test) `xx → eng_Latn`.
  2. Embed the **translated English** questions with BGE-M3 (BGE is strongest in English space — this is the
     whole point: native Luganda/Akan embeddings may be weak).
  3. Retrieve nearest neighbor **within the same subset** by translated-English cosine.
  4. **Copy the neighbor's ORIGINAL native-language answer** (NOT translated) into TargetR1F1/RLF1 — the
     reference is Luganda/Akan, so ROUGE needs native tokens. Translation improves the *match*, never the answer.
  5. **A/B on val**: translation-pivot vs native-BGE dense, per subset; keep the winner (one variable, val-gated).
- **Why it can beat native dense**: matches meaning in a space the encoder handles well; for Aka (char copy
  only 0.384, no model covers it) this is the most promising single move.

### train∪val corpus rule (applies to ALL subsets, retrieval AND submission)
- **Corpus = Train.csv ∪ Val.csv** (both have answers). Test rows retrieve from the combined pool.
- **Leave-self-out** when scoring a val row (exclude its own ID) so val stays an honest predictor; **drop exact
  (q+a) twins** to avoid verbatim leak (same guard as PF-1).
- Net effect: pools grow Aka 4455→5569, Lug 3383→4229, Swa 2070→2588, Eng_Uga 7624→9312, etc. More near-twins
  = higher copy ROUGE, biggest on the duplication-heavy subsets (Eng_Eth/Uga had 25–28% near-dups).

### Notebooks to ship (2 Kaggle GPU + 1 local CPU)
| NB | Name | Where | GPU? | Time | Output |
|---|---|---|---|---|---|
| **A** | `multiling_dense_retrieval` (BGE-M3, ALL 7 ROUGE subsets, corpus=train∪val) | Kaggle | yes | ~2–3 h | `neighbors_{train,val,test}.csv` + `.npy` caches, all subsets |
| **B** | `nllb_translate_pivot` (Aka+Lug: NLLB-3.3B q→en, BGE embed, native-answer copy) | Kaggle | yes | ~2–3 h | translated-pivot neighbors for Aka/Lug |
| **C** | `select_and_build` (HistGBR ranker per subset on train∪val LSO labels → 2618-row submission + Judge rebuild) | **local CPU** | no | ~1 h | `submission_2026-06-14_retrieval.csv` |
- **A and B run CONCURRENTLY** on Kaggle (2-GPU concurrency) → both done in one ~3h wall-clock block.
- C is **local** (pandas + sklearn HistGBR, no model) — no Kaggle quota, run as soon as A/B neighbors land.
- English neighbors get rebuilt in **A** too (now with train∪val corpus → free English bump on top of current).

### ⏰ Hour-by-hour (≈9h with breaks; assumes 2-GPU Kaggle concurrency, ~5 submissions/day cap)
```
09:00–09:45  SETUP. Upload datasets: (i) Train∪Val combined corpus CSV, (ii) RAFT/embedding caches.
             Kick off NB-A (dense) + NB-B (NLLB translate) CONCURRENTLY on Kaggle GPU. Both now running.
09:45–10:45  While GPUs run: locally write NB-C build (extend stage1b ranker to 7 subsets, train∪val corpus,
             leave-self-out labels, submission assembler + audit). Unit-test on existing English neighbors.
10:45–11:00  ☕ BREAK.
11:00–12:00  NB-A finishes encode (~2h). Pull neighbors_*.csv. Local val eval: dense vs char per non-Eng
             subset (Aka/Lug/Swa) + English re-check with train∪val corpus. Log per-subset R1/RL.
12:00–12:45  🍽 LUNCH.
12:45–13:30  NB-B (NLLB) finishes. Pull translated-pivot neighbors (Aka/Lug). A/B vs native dense on val;
             pick winner per subset (one variable, pre-registered: adopt iff val R1 +≥0.005, no drop).
13:30–14:30  Run NB-C locally: ranker selection on all 7 subsets → build submission_retrieval.csv with the
             chosen source per (subset, column). Audit (2618 rows, ID order, 0 empty, spot-read 5/subset).
14:30–14:45  ☕ BREAK.
14:45–15:00  SUBMIT #1 (the big retrieval submission). 
15:00–15:45  Read LB. Component autopsy vs val projection (which subset over/under-shot). 
15:45–16:45  Judge column: rebuild TargetLLM for Aka/Lug (+ Swa) with the selected real human answers
             (replaces old-mT5/merged). Build submission #2 = Judge-column-only variable vs #1.
16:45–17:00  ☕ BREAK.
17:00–17:15  SUBMIT #2 (Judge variable). Read LB → isolate the Judge delta directly.
17:15–18:00  Tally. If ≥0.71 → done, document. If short → decide overnight English-RAFT Judge run.
18:00–18:30  Kick off the DEFERRED English-RAFT 9h notebook to run UNATTENDED overnight (uses PF-1/PF-2
             from yesterday). Document the day in session_log + experiment_tracker.
```
- **Submission budget**: 2 planned (retrieval, then Judge-variable). Hold ≥1 in reserve for a fix. Never burn
  all daily submissions before the first LB read confirms val→LB transfer still holds.
- **Kaggle session mgmt**: A+B concurrent (don't serialize — wastes 2h). NB-C local frees a GPU slot.
  RAFT overnight uses the slot after A/B are done. Save all `.npy`/neighbor caches as Kaggle datasets so a
  re-run never re-encodes.

### Decision tree
```
NB-A non-Eng dense beats char on val (Aka/Lug/Swa)  → adopt dense; ranker on top
NB-A dense FLAT on a subset (poor BGE coverage)     → that subset waits for NB-B translation pivot
NB-B pivot beats native dense on Aka/Lug            → pivot is the source for that subset
NB-B pivot loses                                    → keep native dense (or char if dense also lost)
train∪val corpus lifts English too                  → free bump; keep
SUBMIT#1 LB ≥ 0.66                                   → Judge rebuild (#2) is the push to 0.70+
SUBMIT#1 LB < val projection                        → autopsy transfer per subset BEFORE #2
End-of-day < 0.71                                    → overnight RAFT Judge run + 2nd submission day
```

### Not doing today (and why)
- **English RAFT 9h session as a daytime job** — deferred to overnight/unattended; its upside (Eng_Gha + Judge)
  is small vs the 41.8% non-English retrieval lever and it would monopolize the GPU all day.
- **Amharic ROUGE** — structurally ~0 (metric artifact); judge-only, untouched.
- **Dense fusion/RRF** — pure dense beat RRF twice; don't re-litigate.
- **Generating answers for low-resource** — copy/translate-pivot of real human answers wins ROUGE; generation
  is a Judge-only lever and slower. Native answers stay native (never submit translated answers).

---

## Experiment Plan — 2026-06-13 (STAGE 2 RAFT — RECALIBRATED after Stage-1b; re-scoped to Eng_Gha ROUGE + English Judge column)

> ⚡ **ACTIVE.** Supersedes the 2026-06-11/12 Stage-2 plan below (its "must beat" bars were calibrated to
> Stage-0 char copy, before dense (Stage-1) and the learned ranker (Stage-1b) ~doubled English copy ROUGE).
> Same one no-retry 9-hour Kaggle session, same RAFT recipe; **what changes is the scope, the bars, and the
> primary deliverable.** Live best = `submission_stage1b_ranker.csv`, **LB 0.5831** (R1F1 0.5837, RLF1 0.5045,
> Judge 0.6941). Leaders ≈ 0.72; gap ≈ 0.137.

### What changed since the original Stage-2 plan
Dense + ranker harvested the English ROUGE columns to near the oracle ceiling. The RAFT ROUGE case has
collapsed from "4 English subsets" to **Eng_Gha only**. The genuinely untouched lever is now the **Judge /
TargetLLM column** (0.26 weight, unchanged since 06-09).

### Recalibrated bars — RAFT must beat the LIVE source per (subset, column)
| Subset | Live ROUGE source | R1 bar | RL bar | RAFT outlook |
|---|---|---|---|---|
| Eng_Uga | ranker copy (Stage-1b) | **0.804** | ~0.74 | ❌ generation beating 0.80 copy ~impossible; **bonus only** |
| Eng_Ken | ranker copy (Stage-1b) | **0.793** | ~0.77 | ❌ near ceiling (oracle@3 0.874); **bonus only** |
| Eng_Eth | ranker copy (Stage-1b) | **0.633** | ~0.59 | ⚠️ hard; **bonus only** |
| Eng_Gha | **model (AQ14B)** | **0.457** | **0.277** | ✅ **PRIMARY ROUGE target** — copy fails here (dense only 0.366); RL bar 0.277 is the softest on the board |

- Bars are val numbers; +0.03 noise margin on the 150-row/subset val slice still applies on top before any swap.
- **Eng_Uga/Ken/Eth swap into ROUGE columns only if RAFT clears their (much higher) ranker bar** — not expected;
  do not plan around it. If RAFT somehow beats 0.80 on Eng_Uga, that's a re-plan-the-endgame result.

### The re-scoped bet (primary deliverable = the Judge column)
Train **AQ14B (Qwen3-14B CPT) + LoRA** on the **4 English subsets** (18,062 rows) with top-k leave-self-out
retrieved exemplars in every prompt (RAFT). Two ways to win, in priority order:
1. **English TargetLLM (Judge) rebuild — PRIMARY.** RAFT answers are relevant + reference-styled + complete →
   replace the old AQ14B/Sunbird English answers in TargetLLM (fixes Eng_Eth template echo + Eng_Uga dup
   collapse). This is a one-column-variable submission vs `submission_stage1b_ranker.csv`, so the **Judge
   delta reads directly off the LB** (ROUGE columns stay byte-identical → must come back unchanged).
2. **Eng_Gha ROUGE swap — SECONDARY.** If the val slice beats 0.457 R1 / 0.277 RL (+0.03 margin), swap RAFT
   into Eng_Gha's TargetR1F1/TargetRLF1. Softest ROUGE target left on the board.

### Success / failure (re-scoped)
- **Primary success**: LB Judge > 0.6941 AND overall LB > 0.5831, with R1F1/RLF1 unchanged (±0.002 sanity) —
  unless Eng_Gha also swapped, in which case R1F1/RLF1 move only by the Eng_Gha contribution.
- **Secondary success**: Eng_Gha val-slice R1 > 0.487 (0.457 + 0.03) → its ROUGE columns swap too.
- **Failure**: Judge ≤ 0.6941 AND Eng_Gha below 0.457 → nothing swaps; revert TargetLLM to the Stage-1b file;
  `submission_stage1b_ranker.csv` stays live. Autopsy: read 20 English gens/subset (ignoring exemplars?
  echoing template? wrong length?). Nothing lost but the session.

### Is the session worth it? (decision the user must confirm)
- **For**: the Judge column is 0.26 of the score and has been untouched since 06-09; RAFT is the right tool to
  fix its known English faults; Eng_Gha is a free soft ROUGE target on top.
- **Against**: it's the one no-retry 9-hour GPU session, and the ROUGE upside has mostly evaporated.
  The cheaper alternative (non-English dense retrieval, CPU) is still on the table and untried.
- **If confirmed**: pre-flight (PF-1/2/3 below — all CPU, build before the session) is unchanged and still valid.

### Exemplar source — OVERRIDE: dense BGE-M3 neighbors, not char TF-IDF (user decision 2026-06-13)
The original PF-1 specified char 3–5gram TF-IDF exemplars ("settled by R0-1"). **Overridden:** use the
**Stage-1 BGE-M3 dense top-k neighbors** as RAFT exemplars. Rationale: dense oracle@3 = 0.7153 vs char ~0.628
— the exemplars the model reads should be the best available, and dense top-1 copy already beat char by +0.12
weighted R1. The leave-self-out train neighbors already exist (`stage1_hybrid/outputs/neighbors_train.csv`,
plus `neighbors_val.csv` / `neighbors_test.csv`), so PF-1 reads them instead of recomputing TF-IDF.
- PF-1 exclusion rules (drop self-row + exact (q+a) twins; keep near-dup *different* rows; diversity rerank on
  distinct answers; order worst→best, most-similar LAST) all still apply — just over the dense ranked list.

### Pre-flight, session timeline, merge, decision tree, "not doing"
→ Otherwise unchanged from the 2026-06-11/12 Stage-2 plan below (PF-1 dataset assembly, PF-2 Qwen3
token-budget audit, PF-3 session-time arithmetic; the 9-hour timeline; EXP-R2-2 merge). The **bars + primary
deliverable** (above) override that plan's success criteria, and the **exemplar source is dense** (above).
Re-read PF-1..3 there before building.

---

## Experiment Plan — 2026-06-12 (STAGE 1b: selection lab — close the oracle gap, CPU/Kaggle, no training)

> ✅ **DONE — LB-CONFIRMED 0.5831 (2026-06-13)**, +0.0088 over 0.574257. R1F1 0.5837, RLF1 0.5045,
> Judge 0.6941 (bit-identical). ranker won both columns (wtd val R1 0.6264→0.6510, RL 0.5612→0.5873;
> ~28% of oracle gap). MBR lost again. Projection (0.580–0.585) nailed it. `submission_stage1b_ranker.csv`
> is the new live best. Full results in `experiment_tracker.md` (STAGE-1b section).

### The bet
LB best 0.574257 copies the dense **top-1** neighbor (wtd val R1 0.6264). Oracle@3 = **0.7153**: the better
answer is usually already in the top-3 — the gap (~0.089 wtd R1, ≈ +0.04 LB if fully captured) is pure
*selection*. Test reference-free selectors; expectation: capture 25–50% of the gap. Known risk: MBR-ROUGE
already lost on char candidates (Stage 0); dense candidates may behave differently.

### Selectors (one decision rule each, all reference-free at pick time)
top1 (baseline) | mbr_rouge (pairwise-ROUGE consensus) | mbr_dense (answer-embedding consensus) |
gap{0.005,0.01,0.02,0.04} (trust rank-1 unless near-tie, else mbr_dense) |
ranker (HistGBR on dense/char sims, gaps, length, consensus features — **trained on the 18k leave-self-out
train labels**, evaluated on val; the supervised use of neighbors_train.csv).

### Adoption (pre-registered, per column)
Best selector replaces top-1 iff weighted val gain ≥ +0.005 AND no subset drops > 0.01. Eng_Gha evaluated
but never swapped (model-routed). Output `test_selected.csv` feeds a local build script (one variable vs
the 0.574257 file: only English TargetR1F1/RLF1 picks change; TargetLLM untouched).

### Success / failure
- **Success**: wtd val R1 > 0.6314 (top1 + 0.005) → build + submit; projection at +0.03 capture ≈ LB +0.02.
- **Failure**: nothing passes → top-1 stands; oracle gap needs a generative reader (RAFT reads top-3 and
  writes the answer — selection failing strengthens the RAFT case rather than killing it).

---

## Experiment Plan — 2026-06-11 (STAGE 2: RAFT — LoRA fine-tune WITH retrieved exemplars in-prompt)

> **User decision 2026-06-11: skip Stage 1 (RAG prompting probe), go directly to RAFT.** Rationale: RAFT
> does not require the base model to be good at in-context learning — training teaches attention to the
> exemplars. Accepted risk: if it flops, we can't tell "exemplars ignored" from "format problem" without
> the Stage-1 diagnostic. **Budget: ONE 9-hour Kaggle session (RTX Pro 6000). No retry.**

> 🔄 **REVISED 2026-06-12 (user decision): scope to the 4 ENGLISH subsets only.** Each language line keeps
> its own pretrained model (Sunbird/Sunflower for Luganda, etc.); RAFT-ing those is a later session with
> that model. This also removes the coverage confound: English-RAFT-AQ14B compares directly against
> AQ14B's own no-context English numbers — a clean one-variable read on whether RAFT works.

### The bet
Fine-tune **AQ14B (Qwen3-14B CPT) + LoRA** on **the 4 English subsets** (Eng_Uga, Eng_Gha, Eng_Eth,
Eng_Ken — 18,062 train rows) where every prompt contains the top-k retrieved train Q-A exemplars
(leave-self-out during training). The model learns to fuse retrieved reference phrasing (what wins ROUGE)
with question-specific relevance (what wins the judge). If RAFT proves itself on English, the same recipe
ports to each language's own model line in later sessions.

### Baseline Reference (RECALIBRATED 2026-06-12 from the Stage-0 full-run per-subset tables)

> Stage-0 is **LB-confirmed 0.519238** (R1F1 0.5017, RLF1 0.4139, Judge 0.6941; +0.0936). PF-A confirmed:
> the 3 Target columns are scored independently. The full run **routed Eng_Eth to RETRIEVAL** — under the
> Stage-0 harness AQ14B's Eng_Eth preds rescore at 0.5441 (not run-1's 0.597) and copy 0.5572 wins.
> Eng_Gha is the only model-routed subset. Bars below = the routed Stage-0 source per (subset, column).

| Subset | Model val R1 / RL (Stage-0 harness) | Copy val R1 / RL | **RAFT must beat: R1 / RL** | Stage-0 route | n_test |
|---|---|---|---|---|---|
| Eng_Eth | 0.5441 / 0.4976 | 0.5572 / 0.5263 | **0.5572 / 0.5263** | retrieval | 60 |
| Eng_Uga | 0.4917 / 0.4051 | 0.5747 / 0.5183 | **0.5747 / 0.5183** | retrieval | 744 |
| Eng_Gha | 0.4567 / 0.2767 | 0.3384 / 0.2069 | **0.4567 / 0.2767** | **model** | 491 |
| Eng_Ken | 0.4615 / 0.3588 | 0.6257 / 0.5758 | **0.6257 / 0.5758** | retrieval | 167 |
- Bars are pre-τ-fallback (per-subset post-fallback numbers not printed; fallback worth only ~+0.002
  weighted). Adoption margin +0.03 on the 150-row val slice still applies on top.
- Non-English subsets are OUT OF SCOPE this session (keep their Stage-0/merged sources untouched).
- Stage-0 decisions settle PF-1's retriever: **char 3–5gram TF-IDF, cosine top-k, no RRF** (hybrid
  rejected −0.017), and exemplar value is proven — top-1 copy beat MBR consensus monotonically in k.
- **Even if RAFT beats copy nowhere, it can still win TargetLLM on the English rows** (relevant +
  reference-styled + complete; fixes the Eng_Eth template echo and Eng_Uga duplicate answers).

### Pre-flight (ALL local CPU — burn zero session time; build before the session)
- [ ] **PF-1 — RAFT dataset build, English subsets only** (extends the Stage-0 retrieval code).
  Retrieval → rerank → exemplar assembly pipeline (per subset, within-subset corpus):
  1. **First-stage retrieval**: char 3-5gram TF-IDF cosine over the subset's train questions (or the
     Stage-0 hybrid RRF if its full run adopted it) → ranked candidate list per query question.
  2. **Candidate exclusion (train rows only)**: drop self (by row index) AND any exact
     (question+answer) twin rows — a twin in the prompt is a verbatim answer leak. Near-duplicate
     questions that are *different rows* STAY: they teach the copy-when-matched behavior we want.
  3. **Diversity rerank**: walk the ranked list, skip candidates whose ANSWER is an exact duplicate of an
     already-selected exemplar (3 identical answers waste context; distinct phrasings carry more signal).
  4. **Budget rerank**: take top-k surviving candidates (k=3 target); PF-2's audit drops k→2→1 per row if
     over budget — an exemplar is always included whole or not at all, never clipped.
  5. **Ordering**: exemplars worst→best similarity, **most-similar LAST** (adjacent to the question —
     recency attention bias).
  - Val/Test rows: same pipeline, corpus = full subset train, no exclusions.
  - Output: `train_raft.csv` / `val_raft.csv` / `test_raft.csv` (English rows only) with exemplar columns
    → upload as a Kaggle dataset.
- [ ] **PF-2 — token-budget audit under the Qwen3 tokenizer** (06-08 lesson: audit BEFORE GPU):
  - Per subset: tokens of (k exemplars + question + answer) at k=3/2/1. English ≈ 1.2–1.3 tok/word,
    answers ~77–100 words → k=3 full sequences ≈ 700–900 tok; expect MAX_SEQ_LEN=1024 to cover p95+.
  - Rule: **drop exemplars (k→2→1) before ever clipping; NEVER clip the answer/EOS** (the MAX_SEQ_LEN=512
    forced-EOS bug must not recur). Deliverable: per-subset {k, MAX_SEQ_LEN} + tokens/step → feeds PF-3.
- [ ] **PF-3 — session time rehearsal (arithmetic, not vibes)**: 18,062 rows → ~2,258 steps/epoch at eff.
  batch 8; at MAX_SEQ_LEN 1024 expect ~2× run-2's s/step. If 1 epoch projects < 3 h, allow epoch 2 to run
  until the wall-clock guard. **Guard callback: training hard-stops at T+4h30m regardless of step count**
  so val+test generation always fit. Checkpoints every 300 steps.

### EXP-R2-1: The 9-hour session (one run: train → val-slice → full test)
- **Change vs AQ14B run-2 (the variable)**: prompt format gains retrieved exemplars (RAFT). Held: LoRA
  r/α/dropout, lr 1e-4, bf16, completion-only labels, optimizer. **Acknowledged confounds (forced):**
  English-only data mix (4 subsets vs run-2's 6) and time-capped epochs (log loss curve — still-falling = info).
- **Session timeline (hard caps):**
  ```
  0:00–0:30  setup: wheels, sharded base load, attach RAFT dataset
  0:30–5:00  train (wall-clock guard at 4h30m of training; ~2,258 steps/epoch, epoch 2 if time allows)
  5:00–6:00  val-slice generation: fixed seeded 150 rows/subset (600 gens), corrected per-subset kwargs
  6:00–7:45  FULL English test generation (1,462 rows) — runs even if val looks mixed; per-subset kwargs
  7:45–9:00  buffer + save adapter + all CSVs (val_slice_results, test_predictions, training_log)
  ```
- **Success criterion (per subset, val slice, +0.03 noise margin on 150 rows):** beats the "must beat"
  column above → that (subset, column) swaps in. Headline scenarios (R1, recalibrated 06-12):
  **Eng_Gha > 0.487** (only model-routed subset — RAFT's likeliest ROUGE win; its RL bar 0.2767 is the
  softest target on the board); **Eng_Eth > 0.587, Eng_Uga > 0.605, Eng_Ken > 0.656 = jackpot**
  (generation beats the copy ceiling).
- **Failure criterion:** below the *no-context model* column → RAFT didn't take; nothing swaps into ROUGE
  columns; adapter still evaluated for TargetLLM (relevance/completeness read on the English rows).
- **Rollback:** Stage-0 submission stays live. Nothing is lost but the session.

### EXP-R2-2: Merge + submit (CPU, after the session)
- Per (English subset, column): RAFT output replaces the Stage-0 source only where the slice cleared the
  margin. Non-English rows: byte-identical to the Stage-0 file.
- **TargetLLM (English rows)**: RAFT answers are the natural candidate (relevant, complete,
  reference-styled; fixes the Eng_Eth template echo and Eng_Uga duplicate-answer collapse). If ROUGE
  columns end up pure Stage-0, submit the RAFT file as an English-TargetLLM-only change vs Stage-0 →
  judge delta reads directly off the LB components.
- **Success:** LB > Stage-0's LB. **1 submission** (2 max if isolating a judge-only variant is warranted).

### Decision Tree
```
PF-3 projects 1 epoch > 4.5h → reduce k globally to 2 → still over → subsample Eng_Uga (largest) first
R2-1 beats copy on Eng_Uga/Eng_Ken → retrieval+generation is the endgame; Stage 3 = port the RAFT recipe
  to each language's own model (Sunbird-Lug next), scale epochs/rank
R2-1 beats only no-context models → Eng_Gha/Eng_Eth ROUGE columns swap; rest stay Stage-0; RAFT serves
  English TargetLLM; judge submission
R2-1 below no-context → autopsy offline (read 20 gens/subset: ignoring exemplars? copying verbatim?
  echoing the template?) — this is where the skipped Stage-1 diagnostic gets reconstructed from samples
```

### Not Doing (and why)
- **Stage 1 RAG-prompting probe** — skipped by user decision (logged above).
- **Non-English RAFT this session** — user decision 2026-06-12: each language line has its own pretrained
  model (Sunbird/Sunflower for Luganda; Akan model TBD); RAFT them with their own model in later sessions
  once the recipe is validated on English. Their Stage-0/merged sources stay untouched in the submission.
- **MBR/consensus decoding on RAFT outputs** — adds hours; only after RAFT proves itself.
- **Cross-encoder neural reranking of exemplars** — lexical retrieval is the proven backbone; a reranker
  is a Stage-3 lever only if RAFT error analysis blames exemplar quality.
- **Amharic ROUGE** — still structurally unwinnable; untouched this session.

---

## Experiment Plan — 2026-06-11 (STAGE 1: RAG prompting — retrieved exemplars in-prompt, no retraining)

> ⏭️ **SKIPPED 2026-06-11 by user decision** — going directly to Stage 2 RAFT (above). Kept for the
> exemplar prompt-format and token-budget specs, which Stage 2 reuses.

> **Gated on Stage 0.** Stage 0 (below) is packaged and running off-machine. Stage 1 starts only after
> its full-run val tables + LB result are logged. Stage 0's LB also implicitly tests PF-A (per-column
> scoring): if the ROUGE components don't move the way val predicts, autopsy before touching Stage 1.
> Stage 1 attacks what Stage 0 cannot: (a) the **LLM-Judge column** (0.26 weight, untouched so far at
> 0.6922), and (b) the **model-routed ROUGE subsets** (Eng_Eth, Eng_Gha — where generation beats copy).

### Baseline Reference (expected post-Stage-0)
- **LB**: Stage-0 result (fill in when confirmed; current floor 0.425615). Judge component: 0.6922.
- **ROUGE columns**: retrieval-copy on 5 subsets (val R1 ~0.54–0.63 each), model on Eng_Eth (0.597) /
  Eng_Gha (0.456), merged-file Amh_Eth. Copy ceilings to beat: Lug 0.538, Swa 0.609, Eng_Ken 0.626, Eng_Uga 0.575, Aka 0.384.
- **TargetLLM weak spots**: Aka_Gha = old mT5 0.27-era answers (worst judge subset, 492 test rows);
  Amh_Eth = 34% truncated mid-sentence (judged completeness); Eng_Eth template echo; Eng_Uga dup answers.
- **Eval protocol**: same Val.csv split, official `rouge_score`, per-subset tables. Judge has NO local
  metric — it is measured only via a single-variable LB submission (EXP-R1-2).

### Pre-flight (CPU, before any GPU session)
- [ ] **PF-1**: Log Stage-0 full-run val tables + `decisions.json` + LB components into the tracker.
- [ ] **PF-2 — exemplar token-budget audit** (lesson from the 06-08 audits: audit BEFORE burning GPU):
      tokenize `k=3` retrieved Q-A exemplars + question per subset under each generator's tokenizer;
      confirm prompt+gen fits context (Luganda ≈ 3×(219+44) ≈ 800 tok of exemplars alone; Ge'ez 5.8 tok/word).
      Output: per-subset max k that fits, exemplar truncation rule (drop k, never clip an exemplar mid-answer).
- [ ] **PF-3 — prompt formats frozen in advance** (so the probe is one variable):
      AQ14B-LoRA → few-shot blocks in its own trained format (`question: {q}\n\nanswer: {a}`, exemplars
      first, most-similar exemplar LAST, then the real question). Sunflower-32B → `apply_chat_template`,
      exemplars in the user turn, system = "Answer the health question in {language}, in the same style
      as the examples." Decoding = corrected per-subset kwargs from `generate-val-test-fixed.ipynb`
      (batch-subset bug fix included). Retriever = Stage-0 winner; exemplars = its top-k.

### Experiment Queue (ordered; ONE variable each)

#### EXP-R1-0: Few-shot RAG probe — does in-context retrieval help generation? (1 GPU session)
- **Hypothesis**: conditioning generation on the top-3 retrieved train Q-A pairs transfers reference
  phrasing into a *relevant* answer — lifting model-routed subsets above their no-context scores, and
  possibly beating copy on retrieval subsets where top-1 sim is mid.
- **Change (one variable)**: prompt gains k=3 retrieved exemplars. Same model, same adapter, same decoding.
- **Setup**: two probe subsets spanning both regimes, on a fixed seeded 300-row val slice each:
  - (a) **Eng_Gha** on AQ14B-LoRA — biggest model-routed subset (491 test rows). Comparator: 0.456 (no-context model).
  - (b) **Lug_Uga** on Sunflower-32B chat — retrieval-routed. Comparators: 0.538 (copy) and 0.226 (fine-tuned Sunbird).
- **Success criterion**: (a) R1 > 0.476 (+0.02) → RAG prompting validated for model-routed subsets.
  (b) R1 > 0.538 → generation replaces copy (big win); secondary: (b) ≫ 0.226 confirms in-context ≫ fine-tune for Luganda.
- **Failure criterion**: (a) ≤ 0.456 AND (b) ≤ 0.30 → in-context exemplars don't transfer; skip to EXP-R1-2's
  copy-based TargetLLM variant and re-scope Stage 2.
- **Est. time**: ~2–3 h GPU (600 gens on 14B + 32B). **Rollback**: n/a (read-only probe).

#### EXP-R1-1: Scale RAG prompting to winning regimes + swap ROUGE columns (1 GPU session)
- **Hypothesis**: probe gains hold on full val; per-(subset,column) swaps lift the weighted ROUGE columns.
- **Change (one variable — the column source per subset)**: run full-val + test RAG generation for every
  subset in the regime(s) the probe validated; swap into TargetR1F1/RLF1 **only where full-val beats the
  Stage-0 source by > 0.01** (per column, per subset). Everything else stays Stage-0.
- **Success criterion**: weighted val R1/RL above Stage-0 finals; every swapped subset individually better.
- **Failure criterion**: no subset clears +0.01 → ROUGE columns stay pure Stage-0 (RAG gens still feed R1-2).
- **Est. time**: ~4–6 h GPU. **Rollback**: Stage-0 submission file.

#### EXP-R1-2: TargetLLM rebuild — the judge experiment (1 GPU session + 1 LB submission)
- **Hypothesis**: judge (0.6922) has headroom; its known per-subset faults are fixable with answers that are
  *relevant, complete, fluent, in-language*:
  - **Aka_Gha**: replace old-mT5 answers with retrieval-copy (real human Akan answers) — or RAG gens if the
    probe shows a model can produce Akan in-context (stretch; language-id check mandatory).
  - **Amh_Eth**: regenerate with corrected kwargs (`max_new_tokens` 128→288, min floor, batch-bug fix) —
    kills the 34% mid-sentence truncation hurting judged completeness.
  - **Eng/Swa/Lug**: RAG-prompted gens from R1-0/R1-1 where they look better (relevance + reference style);
    strip the Eng_Eth template echo either way.
- **Change (one variable at the submission level)**: ONLY the TargetLLM column differs from the Stage-0 file.
  ROUGE columns byte-identical → LB ROUGE components must come back unchanged, so **the judge delta is read
  directly off the LB**. (Per-subset judge attribution is impossible on an aggregate LB — accepted; the
  bundle is one column-level variable, components logged for any autopsy.)
- **Success criterion**: LB Judge > 0.6922 AND overall LB > Stage-0 LB. ROUGE components unchanged (±0.002, sanity).
- **Failure criterion**: Judge drops → revert TargetLLM to merged-file answers; autopsy which subset bundle
  member likely caused it (start with Aka copy-relevance).
- **Est. time**: ~3–4 h GPU + 1 submission. **Rollback**: Stage-0 file stays live.

### Decision Tree
```
Stage-0 LB confirms val→LB → proceed; ROUGE components off-pattern → PF-A autopsy FIRST
R1-0 (a) wins, (b) loses → RAG only for model-routed subsets; copy keeps retrieval subsets
R1-0 (b) > 0.538       → generation is the new backbone for ROUGE columns too (big result — re-plan Stage 2 around it)
R1-0 both lose         → skip R1-1; R1-2 ships copy-for-Aka + Amharic-completeness only
R1-2 judge up          → new best; Stage 2 = RAFT fine-tune (leave-self-out exemplars) on the validated regime
R1-2 judge down        → revert column; judge stays merged-file; Stage 2 decision on ROUGE evidence alone
```

### Not Doing (and why)
- **RAFT fine-tuning (retrain with exemplars in-prompt)** — that is Stage 2; it needs R1-0/R1-1 to prove
  the model uses in-context exemplars at all before paying for a retrain.
- **Dense/embedding retrieval** — still deferred; lexical retrieval is the proven backbone and the exemplar
  source. Revisit only if RAG gains plateau and error analysis blames retrieval misses.
- **Local LLM-judge proxy** (running a 32B as offline judge on val) — a GPU session to build a noisy proxy;
  the LB measures the real judge for one submission. Only reconsider if R1-2 fails and we need iteration.
- **Touching Amh_Eth ROUGE columns** — still structurally ~0 (metric artifact). Judge-only, forever.
- **New base models for Akan generation** — copy-into-TargetLLM is the cheap fix; model hunting only if
  the judge result shows Akan still floors the column.

---

## Experiment Plan — 2026-06-11 (STAGE 0: Retrieval-only pipeline — kNN over train answers)

> ✅ **DONE — LB-CONFIRMED 0.519238 (2026-06-12)**, +0.0936 over 0.425615. R1F1 0.5017, RLF1 0.4139,
> Judge 0.6941. Full results in `experiment_tracker.md` (STAGE-0 section) + `decisions.json`.
> Outcomes: hybrid rejected, MBR rejected (top-1 wins), routing = retrieval everywhere except Eng_Gha,
> τ=0.4 (R1) / τ=0 (RL). PF-A confirmed. Stage 2 (above) is the active plan.

> Motivated by the 2026-06-11 research finding (`research_notes.md`): top-1 lexical copy of the nearest
> train answer scores val R1 **0.4661 weighted** vs the LB-best file's R1F1 0.3872, beating the fine-tuned
> models on 5 of 7 ROUGE-scorable subsets (Lug +0.31, Swa +0.28, Eng_Ken +0.18, Eng_Uga +0.09, Aka +0.02–0.06).
> Test→train similarity distribution ≈ val→train on all subsets, so val predicts test.
> **Entirely CPU-local — no Kaggle GPU, no training.** Costs one LB submission at the end.

### Baseline Reference
- **LB best**: 0.425615 (`submission_merged_AQ14B+sunbird-lug.csv`) — R1F1 0.3872, RLF1 0.2767, Judge 0.6922.
- **Retrieval baseline (fixed comparator for all Stage-0 exps)**: char 3–5gram TF-IDF, top-1 copy →
  val R1 weighted **0.4661** / per-subset table in `research_notes.md` 2026-06-11 (`src/knn_copy_diagnostic.py`).
- **Model val R1 per subset** (for routing): Eng_Eth 0.597, Eng_Uga 0.486, Eng_Gha 0.456, Eng_Ken 0.447,
  Swa_Ken 0.331 (AQ14B); Lug_Uga 0.226 (Sunbird); Aka_Gha ~0.32 (mT5); Amh_Eth judge-only.
- **Eval protocol (same for every exp)**: official `rouge_score` (default tokenizer, stemmer ON), same
  `src/data/Val.csv` split (n per subset matches the tracker), per-subset R1/RL + n_val-weighted mean.

### Pre-flight (before any experiment)
- [ ] **PF-A — Target-column semantics**: confirm from the competition page that `TargetR1F1` / `TargetRLF1` /
      `TargetLLM` are each scored by their own metric (R1-F1 / RL-F1 / LLM-judge). The whole per-column
      routing design rests on this. If they are NOT scored independently, EXP-R0-4's column strategy
      collapses to a single best-blend column (plan would be revised).
- [ ] **PF-B — Harness**: refactor `knn_copy_diagnostic.py` → `src/retrieval_lab.py`: takes a retriever +
      selection rule, emits the standard per-subset val table. All exps below run through this one harness.

### Experiment Queue (ordered; ONE variable each; all CPU-minutes)

#### EXP-R0-1: Hybrid lexical retrieval (word + char TF-IDF, RRF fusion)
- **Hypothesis**: word-level TF-IDF captures topical overlap that char n-grams dilute; fusing ranks lifts
  top-1 quality, especially on long questions (Aka_Gha, Eng_Gha — the weakest copy subsets).
- **Change (one variable — the retriever)**: char-TFIDF → RRF(char-TFIDF, word-TFIDF). Selection stays top-1 copy.
- **Success criterion**: weighted copy R1 > **0.471** (+0.005) AND no subset down > 0.01.
- **Failure criterion**: weighted R1 ≤ 0.4661 → keep char-only retriever.
- **Est. time**: ~30 min. **Rollback**: char-only retriever.

#### EXP-R0-2: Top-k consensus selection (MBR over retrieved candidates)
- **Hypothesis**: among the top-k retrieved answers, the one with max mean ROUGE vs the other k−1 is the
  "modal phrasing" for that question cluster → beats trusting rank-1, esp. where top-1 sim is mid (0.4–0.7).
- **Change (one variable — the selection rule)**: top-1 copy → MBR-select over top-k (sweep k ∈ {3,5,10};
  retriever fixed = EXP-R0-1 winner). Run twice: utility=R1 and utility=RL (→ candidate per-column outputs).
- **Success criterion**: weighted R1 > EXP-R0-1 winner + 0.01.
- **Failure criterion**: ≤ winner → keep top-1 copy.
- **Est. time**: ~1 h (k×k ROUGE per row, CPU). **Rollback**: top-1 copy.

#### EXP-R0-3: Per-subset routing + low-similarity fallback
- **Hypothesis**: retrieval wins 5 subsets, models win Eng_Eth/Eng_Gha; *within* retrieval subsets, rows with
  low top-1 sim are off-topic copies → falling back to the model answer on those rows beats either pure source.
- **Change (one variable — the router)**: per (subset, column): pick retrieval vs model output by val table;
  within retrieval subsets, rows with top-1 sim < τ get the model answer. Sweep τ ∈ {0 (off), 0.3, 0.4, 0.5}
  — **coarse grid only** (τ overfits if fine-tuned per subset). Model answers = existing val predictions
  (AQ14B run-1 / Sunbird / mT5 — same files the tracker numbers come from).
- **Success criterion**: weighted val R1 ≥ max(pure-retrieval, pure-model) per subset; overall ≥ EXP-R0-2 + 0.005.
- **Failure criterion**: τ>0 never beats τ=0 → ship routing without fallback.
- **Est. time**: ~45 min. **Rollback**: τ=0 (subset-level routing only).

#### EXP-R0-4: Build, audit, submit `submission_stage0_retrieval.csv`
- **Change**: assemble the 2618-row submission from the EXP-R0-3 winner, run test-side retrieval:
  - **TargetR1F1** = R1-utility retrieval output (or model answer where routed).
  - **TargetRLF1** = RL-utility retrieval output (or model answer where routed).
  - **TargetLLM** = **unchanged** answers from `submission_merged_AQ14B+sunbird-lug.csv` (protects Judge 0.6922 —
    copied answers to near-miss questions risk judge relevance penalties).
  - **Amh_Eth**: model answers in ALL THREE columns (ROUGE unwinnable; judge is the only signal).
- **Audit before submit (same checklist as prior merges)**: exactly 2618 rows, exact ID match to
  SampleSubmission, 0 empties/stubs, per-subset row counts, spot-read 5 rows/subset.
- **Success criterion**: **LB > 0.425615** (projection: R1F1 0.387→~0.46, RLF1 0.277→~0.40, Judge ~flat → LB ≈ 0.47–0.49).
- **Failure criterion**: LB ≤ 0.425615 → keep old file live, autopsy per-component LB deltas (which column underperformed val).
- **Est. time**: ~1 h build+audit. **Costs 1 submission.**

### Decision Tree
```
PF-A fails (columns not scored separately) → redesign R0-4 as single-blend column; R0-1..3 still valid
EXP-R0-1 wins → adopt hybrid retriever everywhere
EXP-R0-2 wins → consensus becomes default selection; else top-1
EXP-R0-3: fallback helps → ship with τ*; else subset routing only
EXP-R0-4 LB > 0.4256 → new best; Stage 1 = RAG prompting of AQ14B with top-k exemplars (judge lift)
EXP-R0-4 LB ≤ 0.4256 → component autopsy (R1 vs RL vs Judge delta) before touching Stage 1
```

### Not Doing (and why)
- **Dense embeddings (BGE-M3/LaBSE)** — lexical already wins big; dense adds GPU+coverage questions. Stage 1.
- **Answer stitching/concatenation of top-2** — RL penalizes padding; precision loss likely. Revisit only if R0-2 flat.
- **RAG prompting / RAFT fine-tuning** — Stage 1/2, after the retrieval-only LB calibration point exists.
- **Touching TargetLLM with retrieval output** — judge relevance risk; keep the proven 0.6922 column intact.
- **Amharic retrieval** — ROUGE structurally ~0 (metric artifact); judge-only subset, model answers stay.

---

## Experiment Plan — 2026-06-09 (Sunbird/Sunflower-32B Luganda: unlock the chat-template prior)

> ⚠️ **SUPERSEDED 2026-06-11** by the Stage-0 retrieval plan above — the kNN-copy finding (Lug copy R1 0.538
> vs Sunbird 0.226) makes retrieval the higher-leverage Luganda path before any further fine-tuning.

### Baseline Reference
- **Best LB-confirmed**: `submission_merged_AQ14B+sunbird-lug.csv` = **0.425615** (R1F1 0.3872, RLF1 0.2767, Judge 0.6922).
- **Sunbird-32B Luganda val** (the subset we're improving): **R1 0.2260 / R2 0.0670 / RL 0.1512** (n=846).
  - Trained raw-format LoRA: prompt `question: {q} context: <Lug_Uga>\n\nanswer:`, eos=`tokenizer.eos_token_id`,
    MAX_SEQ_LEN=768, max_new=588/min_new=48/lp=1.3, r=16/α=32/dropout=0.05, lr=1e-4, 3 epochs, select by eval_loss.
  - Length is healthy: val gen/ref **median 0.97** (mean 1.46 only from short-ref tail). Truncation ~1% at 768.
- **Weakest remaining subsets**: Lug_Uga (this plan) and Aka_Gha (still old mT5 — next target after Luganda).

### Root-cause hypothesis (from 2026-06-09 second-opinion review, filtered against measured data)
**Sunflower-32B is an instruction-tuned Qwen3 model — it ships a chat template (`<|im_start|>…<|im_end|>`),
and the current notebook bypasses it with a raw `question:/answer:` format.** The LoRA is therefore forced to
relearn the I/O protocol from scratch on 3,383 rows while discarding the model's instruction-following prior —
fighting its strongest prior instead of using it. This is the most likely cap on the score.
- **Confirmed red herring (do NOT spend a run on it):** generation length — measured median gen/ref 0.97.
- **Confirmed already-addressed:** sequence truncation — MAX_SEQ_LEN is already 768 (reviewer read the old 512).

### Experiment Queue (ordered: cheapest-decisive first)

#### EXP-SUN-0: Zero-shot base-model probe (NO training) — the decision gate
- **Hypothesis**: If the base model *with its chat template* already scores near/above the fine-tuned-raw 0.226,
  the raw format is conclusively the bottleneck and fine-tuning was mostly undoing the model.
- **Change**: none to training. Just run val ROUGE on the **base Sunflower-32B (no adapter)** under two prompts:
  (a) proper `apply_chat_template` (system="Answer the health question in Luganda." + user=q), and
  (b) the current raw format. Compare both to the current fine-tuned-raw = 0.226.
- **Success criterion (decides EXP-SUN-1 scope)**:
  - If (a) ≳ 0.20 and (a) ≫ (b): template is the lever → do EXP-SUN-1 as the headline.
  - If (a) ≪ 0.226: fine-tuning *is* adding real value; template still worth testing but lower upside.
- **Est. time**: ~30–45 min (inference only, no train). **Rollback**: n/a (read-only probe).

#### EXP-SUN-1: Retrain LoRA using the native chat template end-to-end
- **Hypothesis**: Training + inference in the model's own chat format lets the LoRA add Luganda QA on top of
  the instruction prior instead of replacing it → higher val ROUGE than 0.226.
- **Change (exactly one protocol, applied consistently to train AND inference — they must match)**:
  - Prompt build: raw `question:…answer:` → `tokenizer.apply_chat_template([system, user], add_generation_prompt=True)`.
  - Stop token: `tokenizer.eos_token_id` → `<|im_end|>` (`convert_tokens_to_ids('<|im_end|>')`).
  - Drop the vestigial `context: <Lug_Uga>` tag (no real context behind it; tokenizes to junk).
  - Everything else **held fixed** vs baseline (r/α/dropout, lr, epochs, MAX_SEQ_LEN, gen kwargs).
- **Config diff**:
  ```
  make_prompt: 'question: {q} context: <Lug_Uga>\n\nanswer:'  →  apply_chat_template(system+user)  (CHANGED)
  stop token : eos_token_id (151645?)                          →  <|im_end|>                         (CHANGED)
  Cells touched: 4 (prompt), 9 (train tokenize), 15 & 16 (val/test gen) — byte-for-byte identical format
  all other hyperparameters                                    →  unchanged
  ```
- **Success criterion**: Luganda val R1 > **0.2260** (baseline) — ideally > EXP-SUN-0 (a) base-zero-shot.
- **Failure criterion**: val R1 < 0.2260, or generations come back in the wrong language / degenerate.
- **Est. time**: ~2–3 h (full retrain + val). **Rollback**: keep `submission_merged_AQ14B+sunbird-lug.csv` (0.425615) as the live best; only swap Luganda if EXP-SUN-1 test ROUGE beats it.

#### EXP-SUN-2: ROUGE-based checkpoint selection (fold into EXP-SUN-1's run — free)
- **Hypothesis**: eval_loss-best ≠ ROUGE-best; selecting on ROUGE may recover points the eval_loss criterion misses.
- **Change**: in the EXP-SUN-1 run, set `save_total_limit=None` (keep every epoch checkpoint) and generate-eval
  val ROUGE at each saved checkpoint; pick the **highest-ROUGE** checkpoint, not lowest-eval_loss.
- **Note**: this is *measurement*, not a training-variable change, so it's safe to run alongside EXP-SUN-1.
- **Success criterion**: best-ROUGE checkpoint ≥ last-checkpoint ROUGE (quantifies any selection gap).
- **Est. time**: +30 min over EXP-SUN-1.

#### EXP-SUN-3 (optional, only if EXP-SUN-1 wins): inference-only length nudge
- **Change**: `length_penalty` 1.3 → 1.0, `max_new_tokens` 588 → ~p95 of ref tokens. One inference-side variable.
- **Priority**: LOW — median gen/ref is already 0.97; expected to be marginal. Skip unless time remains.

### Ready-to-run code
- **`notebooks/sunflower-32b-chat.ipynb`** — built 2026-06-09 from `sunflower-32b.ipynb`. Implements SUN-0
  (probe cell, runs before LoRA is attached), SUN-1 (chat-template train+inference, `<|im_end|>` stop, no
  `context:` tag), SUN-2 (`save_total_limit=None` + checkpoint ROUGE-sweep cell), and the val/test
  postprocess fix. Same Kaggle attachments as the original (4 model parts + wheels + sft-data).

### Bug fix to bundle into any retrain (not an experiment — just correctness)
- **Val/Test postprocess mismatch**: Cell 11 (val) scores RAW preds; Cell 12 (test) applies `postprocess()`
  (sentence-dedupe) before writing the submission. Apply the **identical postprocess in both** so val ROUGE
  faithfully predicts the submitted output.

### Decision Tree
- **After EXP-SUN-0**: (a) ≫ current → template confirmed, run EXP-SUN-1 with high confidence. (a) ≈/< current →
  run EXP-SUN-1 anyway (cheap relative to the upside) but temper expectations; the ceiling may be the model itself.
- **After EXP-SUN-1**: val R1 > 0.226 → generate test, merge into best file, **submit to confirm LB > 0.425615**.
  Flat/worse → log why (wrong-language? format mismatch?), keep 0.425615 live, reconsider model choice for Luganda.
- **Then**: pivot the same template-aware recipe to **Aka_Gha** (the last floor; needs a Ghanaian/Akan-capable model).

### Not Doing (and why)
- **Chasing generation length as a primary lever** — measured val gen/ref median 0.97; not the bottleneck.
- **Raising MAX_SEQ_LEN further** — already 768, covers p99 (~766); only ~1% truncated.
- **Changing LoRA rank / lr / epochs in the same run as the format change** — would confound the format result.
  Tune those only *after* the format question is settled (separate experiments).

---

> ## 🔄 STATUS UPDATE — 2026-06-05 (older context; superseded by the 2026-06-09 plan above)
>
> The plan below is **stale**. Since 05-31 the project (a) proved the decoding/length fix lifts
> English ROUGE-1 to ~0.33 (EXP-5, English-only, val only), and (b) **pivoted off mT5 entirely** to
> a LoRA-fine-tuned **AfriqueQwen-14B** (Qwen3-14B-Base, decoder-only) that scores ~0.45–0.60 R1 on
> English val. **Neither has a confirmed LB score** — mT5 EXP-1b (LB 0.2788) is still the only number
> on the board. See `experiment_tracker.md` (AQ14B, EXP-5 rows) and Session 2 in `session_log.md`.
>
> **Revised priorities (supersede the EXP queue below):**
> 1. **Get a real LB number for AfriqueQwen-14B** — submit `afrique-14B-run1/submission_trained_subsets.csv`
>    (or confirm if already submitted). Without this we can't tell if the pivot actually beats 0.2788.
> 2. **Add Akan + Luganda to the 14B run** — it currently trains on only 6 of 8 subsets (they're absent).
> 3. **Amharic** — ⚠️ **RE-SCOPED 2026-06-05: NOT a data/model problem — a ROUGE metric artifact.**
>    `rouge-score` strips Ge'ez, so Amharic R1/RL (0.74 of the weight) ≈ 0 for *every* team, including a
>    perfect answer. The 0.038 is leaked Latin acronyms. **Do NOT upsample/augment Amharic for ROUGE — it
>    cannot move.** The only winnable Amharic signal is the **LLM-Judge (0.26)**: produce *complete, fluent,
>    correct Amharic*. Concrete lever = fix Amharic decoding truncation (`min_new_tokens=0`+`early_stopping=True`
>    → 34% truncated mid-sentence) so answers are complete. See `research_notes.md` 2026-06-05 metric-artifact
>    finding. (This kills the long-standing EXP-2 "upsample Amharic" priority.)
> 4. **NLLB-200 direction** (06-04 research note) — decide if still alive or fully superseded by AfriqueQwen-14B.
> 5. **Re-tune AfriqueQwen decoding per-subset** — current params are mT5 hand-me-downs (`min_new_tokens`
>    70–84 tuned for mT5 *under*-generation; Qwen *over*-generates, ratios up to 1.30). **First fix the
>    batch-subset bug** (`kw = _SUBSET_GEN_KWARGS.get(bs[0])` applies row-0's params to the whole batch →
>    sort by subset / per-item) else tuning measures noise. Also align inference truncation 256 → 512.
> 6. **LoRA rank 16 → 32/64** before considering full FT — cheap capacity bump on a strong CPT base.
>    Full FT of 14B is VRAM-infeasible on 48 GB (~80 GB needed); only the 8B is a realistic full-FT trial.
> 7. **MBR decoding** (ROUGE-utility candidate selection) + finally **differentiate the 3 Target columns**
>    (Rouge1 utility → TargetR1F1, RougeL → TargetRLF1). Metric-aligned, inference-only.
>
> **Coverage routing (the architecture going forward):**
> | Subsets | Model | Why |
> |---|---|---|
> | Eng×4, Swa_Ken, Amh_Eth | AfriqueQwen-14B (LoRA) | model covers these; English far ahead of mT5 |
> | Aka_Gha, Lug_Uga | mT5 (current) or **NLLB-200** | AfriqueQwen does NOT cover Akan/Luganda |
> Merge per-subset predictions into one 2618-row submission (audit confirms exact 2618 with the 0.27 mT5 file).
>
> The mT5 EXP-2/EXP-1c/EXP-3 items below are largely **OBE** (overtaken by the 14B pivot). Keep EXP-5's
> length-fix recipe — it transfers to the 14B decoding too.

---

## Baseline Reference (05-31 — mT5 era, now historical)
- **Current best**: EXP-1b — 6-epoch joint mT5-large, bf16, all 8 subsets, no upsampling → **LB 0.278784**
- **Critical floor**: Amh_Eth rouge1 ~0.023 (462 val samples, 1845 train) — extreme low-resource
- **Secondary gaps**: Lug_Uga (0.1025), Eng_Ken (0.1889), Eng_Uga (0.1892)
- **Strongest**: Aka_Gha (0.3218), Eng_Eth (0.3051)
- **PF-2 result**: mT5 CAN represent Akan (ɛ/ɔ lossless) → EXP-4 CANCELLED. No model swap needed.
- **Training saturation**: Loss still declining at epoch 6 (1.7358) — model has capacity for more epochs.

## Session Budget
- **Hardware**: RTX Pro 6000, **9-hour hard cap per Kaggle session**
- `save_steps=300` + `save_total_limit=3` — checkpoints survive early kill

---

## Pre-flight Status
- [x] **PF-1**: bf16 fix + eval_steps 300 + delete `load_metric` — DONE (enabled both baselines)
- [x] **PF-2**: ɛ/ɔ tokenizer check — DONE, PASSED. mT5 handles Akan natively.

---

## Experiment Queue (ordered; ONE variable each)

### EXP-2: Upsample low-resource languages — NEXT
- **Hypothesis**: Oversampling Amh_Eth and Lug_Uga (and to a lesser extent Swa_Ken) so they contribute more gradient will lift their near-zero ROUGE without hurting English.
- **Priority target**: Amh_Eth (rouge1 0.023 → target >0.05), then Lug_Uga (0.103 → target >0.13)
- **Change vs EXP-1b (ONE thing)**: temperature/upsampling over `subset`. Recommended approach:
  - Temperature sampling with T=0.3–0.5: effective_weight ∝ count^T (flattens distribution toward uniform)
  - Or simpler: replicate Amh_Eth 3× and Lug_Uga 2× in the training set
  - Everything else = EXP-1b (6 epochs, same LR, same decoding)
- **Success criterion**: Amh_Eth rouge1 > 0.05 AND mean(Amh+Lug) improves > 1.5 points vs EXP-1b, English subsets not down > 3 points.
- **Failure criterion**: Amharic flat/down, OR any English subset drops > 5 points.
- **Estimated time**: ~3–6 h.
- **Rollback**: revert sampling, EXP-1b stays best.

### EXP-1c: Extend to 9–10 epochs (optional, low-risk)
- **Hypothesis**: Loss is still declining at epoch 6 — 3 more epochs may yield another +0.01–0.02 LB.
- **Change vs EXP-1b**: num_train_epochs 6 → 9 or 10. Everything else identical.
- **Can run in parallel with or before EXP-2** if a session has time.
- **Success criterion**: val ROUGE-1 > 0.22, LB improvement.
- **Failure criterion**: val ROUGE plateaus or regresses (overfitting signal).
- **Estimated time**: ~5–7 h (3 extra epochs on same data).

### EXP-5: Decoding tuning (free win — no retraining)
- **Hypothesis**: ROUGE is recall-sensitive. Tuning length_penalty + min_length on the EXP-1b checkpoint costs inference time only.
- **Change (ONE at a time)**:
  1. length_penalty: 1.0 → 1.5 → 2.0 (longer outputs = more recall)
  2. min_length: 0 → 20 → 30
  3. num_beams: 4 → 6
  4. Per-language params once per-language val ROUGE reveals patterns
- **Align train-eval decoding** with final decoding after settling (best-checkpoint selection must match inference).
- **Success criterion**: Overall val ROUGE-1 up > 0.5 point vs EXP-1b decoding.
- **Failure criterion**: no gain or degenerate/over-long outputs.
- **Estimated time**: ~1–2 h (inference only on checkpoint).
- **Can run immediately** — no training needed.

### EXP-3: Curriculum (high-resource warm-up → joint)
- **Hypothesis**: Warming up on English/high-resource first, then joint-training all 8, bootstraps the never-seen languages via cross-lingual transfer.
- **Change (ONE thing)**: two-stage schedule (stage A: English subsets ~2 epochs; stage B: all subsets ~4–6 epochs). Sampling = whatever won between EXP-2/EXP-1c.
- **Success criterion**: low-resource mean ROUGE-1 improves > 1.0 point vs current best.
- **Estimated time**: ~6–8 h.
- **Run only if EXP-2 shows Amharic still stuck after upsampling**.

---

## Recommended Session Order

```
This session (or next):
  1. EXP-5 decoding tuning on EXP-1b checkpoint (1-2h, free win)
  2. If time: EXP-1c (10 epochs) OR EXP-2 (upsampling) — pick one

Next session:
  3. Whichever of EXP-1c/EXP-2 wasn't done
  4. EXP-3 if Amharic still stuck
```

---

## Decision Tree
```
EXP-5 gains      → adopt new decoding params for all future experiments
EXP-5 flat       → keep num_beams=4, length_penalty=1.0
EXP-1c improves  → adopt 10ep as new baseline
EXP-1c plateaus  → 6ep was optimal, stay at EXP-1b
EXP-2 improves   → adopt upsampling → EXP-3
EXP-2 flat/down  → revert → EXP-3 anyway (curriculum may fix Amharic differently)
EXP-3 improves   → final submission candidate
EXP-3 flat       → keep best → submission
```

## Cancelled / Not Doing
- **EXP-4 (Akan model swap)**: PF-2 passed — mT5 handles ɛ/ɔ natively. CANCELLED.
- **Isolating Akan+Luganda into standalone model**: removes cross-lingual transfer. Rejected.
- **Ensembling**: late-stage only, after single-model levers exhausted.
- **Different predictions per Target column**: all three get the same prediction for now.

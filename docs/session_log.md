# Session Log — ITU Multilingual Health QA Competition

## Competition Info
- **Platform**: Kaggle
- **Metric**: ROUGE-1 + ROUGE-2 + ROUGE-L + Semantic Similarity (LLM-based)
- **Languages**: English, Akan, Amharic, Luganda, Swahili (9 language-country configs)
- **Base Model**: google/mt5-large (1.2B params)
- **GPU**: RTX Pro 6000 (Kaggle)

---

## Session 7 — 2026-06-13/14 (Re-plan + build Stage-3 RETRIEVAL DAY notebooks — pivot from English RAFT to non-English dense)

### What We Did
1. **Resumed** from Session 6 (LB best 0.5831, Stage-1b ranker). Read all state files.
2. **Chose English RAFT (Stage 2)**, then **recalibrated it** against the now-live dense+ranker bars: the
   English ROUGE columns are harvested to near-oracle (Eng_Uga 0.804 / Ken 0.793 / Eth 0.633 ranker bars),
   so RAFT's ROUGE case collapsed to **Eng_Gha only**; primary deliverable re-scoped to the **Judge column**.
   Locked exemplar source = **dense BGE-M3 neighbors** (user call). Wrote recalibration into `current_plan.md`.
3. **Built PF-1 (RAFT dataset)** locally — `stage2_raft_build/run_stage2_raft_build.py` already used dense
   neighbors; ran it: `train/val/test_raft.csv`, **0% empty exemplar sets**, Eng_Gha full k=3, Eng_Uga mean
   k≈2.8 (diversity filter binding on its duplicate answers — working as intended).
4. **Built PF-2 token-audit notebook** `notebooks/stage2_pf2_token_audit.ipynb` (CPU/tokenizer-only) — user
   directed: run model/tokenizer steps on **Kaggle, not locally** (saved to memory).
5. **MAJOR re-plan (user goal):** laid down a full hour-by-hour **DAY PLAN for 2026-06-14** targeting 0.71.
   Score math exposed the real lever: **non-English (Aka 492 + Lug 374 + Swa 229 = 1,095 test rows = 41.8%)
   is STILL on char copy** — far bigger than English RAFT. Day flips to **RETRIEVAL DAY**; RAFT deferred to
   an overnight/unattended run.
6. **Built the 3 Stage-3 notebooks** in `stage3_multiling/` (generators + `.ipynb` + README):
   - **NB-A** `nbA_multiling_dense_retrieval` — BGE-M3 dense, **all 7 ROUGE subsets**, corpus = **Train∪Val**,
     leave-self-out, dumps neighbors + dense-vs-char val eval.
   - **NB-B** `nbB_nllb_translate_pivot` — **NLLB-200-3.3B** translates Aka/Lug q→English, retrieves in BGE's
     strong English space, copies the **native** answer.
   - **NB-C** `nbC_select_and_build` — Stage-1b HistGBR ranker extended to 7 subsets + source A/B (native vs
     pivot) + builds `submission_2026-06-14_retrieval.csv` + audit (rebuilds non-Eng TargetLLM; English-LLM
     and Amh stay byte-identical).

### Key Results
- **No new LB submission this session** — all planning + offline builds. LB best stays **0.5831**.
- Strategic finding (saved to memory): **non-English retrieval is the biggest remaining lever**, not RAFT.
- All 16 Stage-3 code cells parse; NB-A leave-self-out offsets + NB-C assembly/audit masks pass synthetic tests.
- PF-1 exemplar build clean (0% empty). PF-2 notebook ready but **not yet run on Kaggle**.

### Current Best
- **Experiment**: Stage-1b ranker — **LB 0.5831** (R1F1 0.5837, RLF1 0.5045, Judge 0.6941). Unchanged.
- File: `submissions/submission_stage1b_ranker.csv`. Leaders ≈ 0.72.

### What's Next (the 2026-06-14 day plan — full hour-by-hour in current_plan.md)
- [ ] **09:00** attach data CSVs; launch **NB-A + NB-B concurrently** on Kaggle (2 GPUs).
- [ ] **~12:00** run **NB-C** (needs NB-A/B neighbors + base `submission_stage1b_ranker.csv`) → audited submission.
- [ ] **~14:45 Submit #1** (retrieval). Read LB vs `nbC_val_results.csv` projection.
- [ ] **~17:00 Submit #2** (non-Eng TargetLLM judge variant).
- [ ] **evening** kick off the deferred English-RAFT 9h notebook (PF-1/PF-2 ready) unattended.

### Blockers / Open Issues
- **Tonight, to unblock 09:00**: (1) Kaggle dataset with Train/Val/Test/SampleSubmission (likely exists);
  (2) **NLLB-200-3.3B** as an offline Kaggle dataset (else NB-B downloads `facebook/nllb-200-3.3B`, internet ON).
- Honest projection: realistic landing **0.64–0.68**; **0.71 is a stretch** that may need a 2nd submission day.
- NB-A memory: largest subset (Eng_Uga, corpus 9,312 × 7,624 queries) builds a ~280 MB sim matrix per subset —
  fine on Kaggle 16 GB, but watch if running everything in one kernel.

### State of the Code
- `stage3_multiling/` — 3 notebooks + 3 builders + README; cells parse; logic-tested; **unrun on Kaggle**.
- `stage2_raft_build/outputs/` — PF-1 RAFT datasets built (English). `notebooks/stage2_pf2_token_audit.ipynb`
  ready to run on Kaggle. RAFT 9h training notebook itself NOT yet built (deferred to overnight).
- No checkpoints this session (no training run).

### Handoff
Session 7 was a planning + build session — **no new LB number; best stays 0.5831 (`submission_stage1b_ranker.csv`)**.
The big realization: the largest untapped lever is **non-English retrieval** — Aka/Lug/Swa are 41.8% of test rows
and still served by the weakest char-copy retriever, while English is already dense+ranker'd to near-oracle. So
tomorrow (2026-06-14) is **RETRIEVAL DAY**: run the three ready-to-go notebooks in `stage3_multiling/` — **NB-A**
(BGE-M3 dense, all 7 subsets, corpus = **Train∪Val**) and **NB-B** (NLLB-3.3B translate-pivot for Aka/Lug) in
parallel on Kaggle, then **NB-C** to rank-select and build the audited submission (it also rebuilds the non-English
judge column). Submit #1 (retrieval) then #2 (judge variant); kick the deferred English-RAFT off overnight. Full
hour-by-hour schedule, attach lists, and honest score math (realistic 0.64–0.68, 0.71 = stretch) are in
`docs/current_plan.md` ("DAY PLAN — 2026-06-14") and `stage3_multiling/README.md`.

---

## Session 6 — 2026-06-13 (Stage 1b: Selection Lab — learned ranker beats top-1, cracks the oracle gap)

### What Happened
- Ran `notebooks/stage1b_selection_lab.ipynb` on Kaggle (BGE-M3 GPU answer-encoding; q-emb feature ON).
  Tested 7 reference-free selectors on the dense top-3 pool vs the top-1 baseline (4 English subsets).
- **`ranker` (HistGBR on 18k leave-self-out train labels) won both columns** and passed pre-registered
  adoption: wtd R1 0.6264→**0.6510** (+0.0246), wtd RL 0.5612→**0.5873** (+0.0261), worst subset drop
  0.0059 (< 0.01). Captures ~28% of the 0.089 R1 oracle gap (oracle@3 reproduced at 0.7153 ✓).
- **MBR lost again** (both flavors, −0.016/−0.018, subset drops 0.14–0.19) — Stage-0 char-pool finding
  holds on dense candidates. Supervised selection >> consensus for this pool.
- gap-heuristic selectors passed but weak (+0.008). Ranker is the clear pick.
- **Built `submissions/submission_stage1b_ranker.csv`** (one variable vs the 0.574257 file): swapped
  TargetR1F1/RLF1 on Eng_Eth/Ken/Uga only; TargetLLM + Eng_Gha + non-English byte-identical. Audit
  PASSED — 2618 rows, 1181 rank-0 picks matched LB-best exactly (0 mismatch), 201/208 cells changed,
  changes concentrated in Eng_Uga where the val gain was largest.

### LB result ✅
- **0.5831 — NEW BEST (+0.0088 over 0.574257).** R1F1 0.5722→0.5837 (+0.0115), RLF1 0.4921→0.5045
  (+0.0124), Judge 0.6941 bit-identical. Projection (0.580–0.585) nailed it; val→LB offset held a 3rd time.
- Ranker selection is now the confirmed ROUGE-column selector for the 3 swapped English subsets.

### Next
- English ROUGE is now well-harvested (dense copy + learned selection). Three levers remain, in order of
  cheapness×leverage: (1) **port dense retrieval to non-English ROUGE** (Lug/Swa/Aka — CPU, proven recipe,
  never applied off English); (2) **the Judge column** (0.26 weight, untouched at 0.6941, TargetLLM still
  old merged answers); (3) **English RAFT** (residual ~0.064 oracle gap, but GPU/no-retry and smallest now).

---

## Session 5 — 2026-06-12 (Stage 1: dense retrieval — BGE-M3 beats char lexical by +0.12 weighted R1)

### What Happened
- User proposed the hybrid retrieval engine (dense BGE-M3 + lexical + RRF, per-language filtering).
  Built `stage1_hybrid/run_stage1_hybrid_english.py` (English subsets; arms: char baseline = exact
  Stage-0 replica, BM25, dense BGE-M3 brute-force cosine, RRF(d+c), RRF(d+c+b); metrics: top-1 copy
  R1/RL + oracle@3 R1; Stage-0 adoption criteria pre-registered). User ran it on Kaggle.
- **Dense won enormously**: weighted top-1 copy R1 0.5074 (char) → **0.6264 (+0.119)**, RL +0.128.
  Eng_Ken 0.6257→0.7988, Eng_Uga 0.5751→0.7672, Eng_Eth 0.5538→0.5946, Eng_Gha 0.3384→0.3663 (model
  0.4567 still wins Eng_Gha). Oracle@3 0.628→0.7153 (new RAFT exemplar ceiling).
- **Pure dense beat both RRF fusions** (rrf_dc 0.5753) — fusing a weaker arm dilutes (rhymes with
  Stage-0's char+word RRF failure). BM25 failed criteria.
- Verified: weighted recomputation ✓, val→test dense-sim distributions match per subset (transfer
  expected), spot-reads = genuine paraphrase captures (dense_sim 0.949 where char_sim 0.465).
- **Built `submissions/submission_stage1_dense_copy.csv`** — dense top-1 copy into TargetR1F1/RLF1 for
  Eng_Eth/Eng_Ken/Eng_Uga (971 rows, stub guard), everything else byte-identical to the 0.519238 file.
  Audit PASSED. Projection: weighted val R1 0.5213→~0.586, RL 0.4274→~0.501 ⇒ **LB ≈ 0.57**.
- Confirmed the LB component weights are ~0.37/0.37/0.26 (R1F1/RLF1/Judge) — reproduces 0.519238 exactly.

### Current State
- ✅ **NEW LB-CONFIRMED BEST: 0.574257** (`submission_stage1_dense_copy.csv`) — **+0.0550** over Stage-0's
  0.519238. R1F1 0.5722 (+0.0705), RLF1 0.4921 (+0.0782), **Judge 0.6941 bit-identical** (single-variable
  design held). Val→LB offset ~−0.01/−0.014, same as Stage-0 — val remains a reliable predictor.
- Component weights 0.37/0.37/0.26 reproduce both LB scores to 6 decimals — twice-confirmed.
- **LB leaders ≈ 0.72** (user-reported); gap ≈ 0.146.
- Dense top-10 neighbor dumps for train (leave-self-out)/val/test exist → RAFT PF-1 input is ready.
- BGE-M3 embedding caches saved (`stage1_hybrid/outputs/*.npy`).

### What's Next
- [ ] **Dense for non-English** (Swa/Lug/Aka): same evaluation, one encode run. Aka_Gha (0.3843 char copy,
      no model alternative) is the biggest open floor; BGE-M3 Luganda/Akan coverage is the question.
- [ ] **Re-scope Stage 2 RAFT**: ROUGE case narrows to Eng_Gha (model-routed, bar 0.4567/0.2767) + the
      TargetLLM judge column (0.6941, 0.26 weight, untouched since 06-09); Eng_Ken/Uga copy ceilings
      (0.80/0.77) likely out of generation's reach. RAFT dataset = the DENSE neighbors (oracle@3 0.7153).
- [ ] Judge-column rebuild remains the largest untouched lever toward 0.72 (old EXP-R1-2 design still valid:
      fix Aka old-mT5 answers, Amharic truncation, Eng_Eth echo, Eng_Uga dups — one column-level variable).

### Handoff
Dense retrieval (BGE-M3, within-subset, brute-force cosine) crushed the char-TFIDF baseline on English and
**confirmed on the board: 0.574257, +0.0550, new best** — with the Judge component bit-identical, proving
the swap was perfectly isolated. Val predicts LB within ~0.014. Next levers, in rough order of
cost-effectiveness: dense copy for Swa/Lug/Aka (one encode run; Akan coverage is the open question), the
untouched TargetLLM judge column (0.26 weight), Eng_Gha (only generation-routed subset), then Stage-2 RAFT
re-scoped around those. LB leaders sit ≈ 0.72.

---

## Session 4 — 2026-06-11/12 (Stage-0 retrieval: full run + LB 0.519238, new best)

### What Happened
- **Stage-0 full run completed off-machine** (`stage0_retrieval.zip` → `outputs/`: submission,
  `decisions.json`, `audit_report.txt`). Pre-registered decisions all resolved automatically:
  - EXP-R0-1 hybrid retriever **rejected** (weighted R1 −0.0171, worst subset −0.036) → char-only kept.
  - EXP-R0-2 MBR consensus **rejected** — plain top-1 copy won both columns (wtd R1 0.4981 / RL 0.4150,
    excl. judge-only Amh_Eth).
  - EXP-R0-3 routing: retrieval on ALL subsets **except Eng_Gha → model**; τ=0.4 model-fallback adopted
    for TargetR1F1, τ=0 for TargetRLF1 → final weighted val R1 **0.5213** / RL **0.4274**.
  - **Surprise: Eng_Eth flipped to retrieval** (plan table assumed model 0.597 > copy 0.561). Generation
    now earns its keep on Eng_Gha only.
  - EXP-R0-4 audit PASSED (2618 rows, exact ID order, 0 empties; 460 dup answers expected with kNN-copy).
- **Submitted → LB 0.519238 (NEW BEST, +0.0936 over 0.425615).** R1F1 0.5017, RLF1 0.4139, Judge 0.6941.
  Val→LB held almost exactly (0.5213→0.5017, 0.4274→0.4139); Judge flat as designed (TargetLLM untouched).
- **PF-A CONFIRMED**: the three Target columns are scored by their own metrics — R1F1/RLF1 moved
  independently per their val numbers, Judge unmoved. The per-column routing architecture is validated.
- **Process bug found**: `run_stage0.py` only PRINTS the per-subset val tables (never writes them);
  the off-machine console log wasn't saved, so per-subset numbers are lost. Local CPU re-run launched
  (stdout → `stage0_retrieval/outputs/full_run_console.log`) to regenerate them.
- User decision (06-11, reaffirmed): **skip Stage 1, go straight to Stage 2 RAFT**, scoped 06-12 to the
  4 English subsets. Stage-0 results strengthen the call: top-1 beating MBR shows nearest-train answers
  transfer near-verbatim (RAFT's premise), and generation winning only 1/7 subsets means no-context
  generation is a dead end — exemplar-conditioned generation is the remaining headroom.

### Current State
- ✅ **NEW LB-CONFIRMED BEST: 0.519238** (`submission_stage0_retrieval.csv`). ROUGE columns = retrieval
  copy (routed); TargetLLM = unchanged merged-file answers (Judge 0.6941).
- Weak spots have MOVED: ROUGE floors are now the model-routed Eng_Gha cells + whatever copy can't reach;
  the TargetLLM column (old merged answers: Aka_Gha old-mT5, Amh_Eth truncation, Eng_Eth echo, Eng_Uga
  dups) is the untouched 0.26-weight lever.
- Stage-2 RAFT plan (current_plan.md 2026-06-11, rev 06-12) is the active plan; its per-subset
  "must beat" table needs recalibration from the re-run per-subset tables (bars are the routed+fallback
  numbers, higher than the old diagnostic copy numbers).

### What's Next
- [ ] Re-run finishes → log per-subset val tables → **recalibrate Stage-2 comparator table** (esp. Eng_Eth,
      now retrieval-routed: bar ≠ 0.597).
- [ ] Stage-2 pre-flight (all local CPU): PF-1 RAFT dataset build (char TF-IDF, settled by R0-1),
      PF-2 Qwen3 token-budget audit, PF-3 session-time arithmetic.
- [ ] Then the one 9-hour Kaggle session (EXP-R2-1) + merge/submit (EXP-R2-2).

### Handoff
Stage-0 retrieval is LB-confirmed at **0.519238** — new best by +0.0936; per-column scoring (PF-A) is now
proven. Top-1 copy + per-subset routing (only Eng_Gha → model) + τ=0.4 R1 fallback is the live submission;
TargetLLM still carries the old merged answers. Next: Stage-2 RAFT on the 4 English subsets per
current_plan.md — but first regenerate the per-subset val tables (local re-run in flight, console log saved
this time) and recalibrate the RAFT "must beat" bars against the actual routed Stage-0 numbers.

---

## Session 3 — 2026-06-08/09 (tokenization audits + Sunbird Luganda beats mT5)

### What Happened
- **Tokenization audits (token-cap / MAX_SEQ_LEN / fragmentation) for two model lines.** Method: load
  only the tokenizer (CPU) and replicate the exact training tokenization to measure real truncation.
  1. **Sunflower-32B (Luganda)**: Luganda fragments **3.30 tok/word**. `max_new_tokens=256` truncated
     43% of refs → 512. `MAX_SEQ_LEN=512` truncated+forced-EOS on **14.2%** of train answers (teaches
     early-stop) → 768 (needs retrain). See `research_notes.md` 2026-06-08.
  2. **AfriqueQwen-14B run-2 (6 subsets)**: Qwen3 frag English ~1.2, Swahili ~2.3, **Ge'ez ~5.8** tok/word.
     Under the *actually-run* kwargs: **Amh_Eth max_new_tokens=128 truncated ~40% of Amharic** (Ge'ez);
     Swa_Ken 256 too low; Eng_Eth under-gen (min=0); Eng_Ken/Eng_Uga over-gen (min-floor + length_penalty).
     CELL 6's `(prompt+answer)[:512]` slices off EOS on overflow → over-gen on Eng_Uga/Swahili.
- **Built `notebooks/generate-val-test-fixed.ipynb`** — reuses the MBR notebook's offline loading
  (wheels + sharded base + adapter) verbatim, swaps MBR/MRT for beam-search generation with the
  **corrected per-subset kwargs**, now **including Amh_Eth**. Writes `val_predictions_fixed.csv` +
  `submission_fixed.csv` (6 subsets). Inference-only — does NOT fix the MAX_SEQ_LEN training bug.
- **Sunbird-32B Luganda trained → beats mT5.** Val R1 **0.2260** (vs mT5 0.1878 / 0.1025), RL 0.1512;
  healthy length (gen/ref median 0.97, no stubs). Luganda is Latin → ROUGE is real, not a Ge'ez artifact.
- **Merged Sunbird Luganda into the LB-best file** → `submissions/submission_merged_AQ14B+sunbird-lug.csv`
  (2618 rows). Audited clean: exact 374-ID Lug_Uga match, order preserved, 0 empties/stubs.

### Current State
- **✅ NEW LB-CONFIRMED BEST: 0.425615** (`submission_merged_AQ14B+sunbird-lug.csv`) — **+0.0089** over the
  prior 0.416759. Components: R1F1 0.3872, RLF1 0.2767, **LLM Judge 0.6922** (Judge drove +0.020 of the gain).
- The Sunbird Luganda swap (old-mT5 R1≈0.10–0.19 → Sunbird R1≈0.226) lifted the board as predicted from val.
- **Luganda floor lifted; Aka_Gha is now the sole remaining floor** (still old mT5 0.27).

### What's Next
- [ ] **Akan (Aka_Gha)** — now the only weak subset served by old mT5. Sunbird is Ugandan-only, so Akan
      needs a different Ghanaian/Akan-capable model (or the AfriqueQwen line if Twi coverage exists).
- [ ] Re-run AfriqueQwen-14B with corrected kwargs (`generate-val-test-fixed.ipynb`), esp. Amharic 128→288.
- [ ] Re-run AfriqueQwen-14B with corrected kwargs (`generate-val-test-fixed.ipynb`), esp. Amharic max_new_tokens 128→288.
- [ ] Sunflower/AfriqueQwen retrains with `MAX_SEQ_LEN` raised (768 / 640–768) to fix EOS-truncation.

### Handoff
Two tokenization audits found real min/max_new_tokens + MAX_SEQ_LEN bugs (Luganda 3.3 tok/word, Ge'ez
5.8; Amharic was truncating ~40% at max=128). A corrected inference notebook exists
(`generate-val-test-fixed.ipynb`). **Sunbird-32B beat mT5 on Luganda and the merged file is now LB-confirmed
at 0.425615 (+0.0089 over 0.416759) — the new best.** `submission_merged_AQ14B+sunbird-lug.csv`.
**Akan (Aka_Gha) is the last remaining floor** (still old mT5 0.27); Sunbird is Ugandan-only so Akan needs a
different Ghanaian/Akan-capable model.

---

## Session 2 — 2026-06-04 (backfilled 2026-06-05 from artifacts; logging was skipped at the time)

> ⚠️ This entry was reconstructed on 2026-06-05 from `research_notes.md` + saved CSV artifacts,
> because Sessions after 2026-05-31 were never written to the log/tracker at the time. Numbers
> below are taken directly from the saved val_results CSVs (firm). LB scores are NOT confirmed
> for either result — neither has been verified on the leaderboard.

### What Happened
Two big undocumented threads happened between 05-31 and 06-04:

1. **EXP-5 — decoding/length fix (English-only regime).** The under-generation root cause from the
   06-04 autopsy (model emitted ~30% of reference length) was fixed via the length controls
   (`min_new_tokens`, `early_stopping=False`, per-subset `length_penalty`). Validated **English-only**
   (4 Eng subsets). gen/ref ratio jumped from ~0.3 → ~0.9–1.3. Mean ROUGE-1 over the 4 English
   subsets ≈ **0.333** (vs EXP-1b's 0.21 overall). Source: `src/val_results.csv`.
   **No LB submission** of this config yet (user-confirmed 2026-06-05).

2. **AfriqueQwen-14B run — ARCHITECTURE PIVOT (undocumented until now).** Abandoned the mT5
   seq2seq line in favour of a **decoder-only causal LM on a Qwen3-14B-Base backbone**
   ("AfriqueQwen-14B"), LoRA fine-tuned (`notebooks/afriquequen_pipeline.ipynb`,
   `lora_fine_tuning.ipynb`, `download_afriquequen.ipynb`, `build_wheels.ipynb`). Trained ~2.3
   epochs / 3200+ steps (train loss 1.32→0.26, eval_loss plateaued ~0.74).
   Val ROUGE-1 (6 subsets, `notebook_ouptuts/afrique-14B-run1/val_results.csv`):
   Eng_Eth **0.597**, Eng_Uga 0.486, Eng_Gha 0.456, Eng_Ken 0.447, Swa_Ken 0.330, Amh_Eth 0.038.
   English avg R1 **0.496 vs mT5 0.333 (+0.16)**; weighted overall ≈ 0.43. gen/ref ratios healthy
   (0.95–1.30) so the gain is model quality, not length. Trained on 6 subsets (Eng×4 + Swa + Amh).
   **Aka_Gha and Lug_Uga are NOT covered by AfriqueQwen at all** (model trained on 20 African langs;
   Akan/Twi and Luganda are not among them) — same structural gap as mT5, must be served by another
   model. A `submission_trained_subsets.csv` exists but its LB status is UNCONFIRMED.

   **Open code issues in `afriquequen_pipeline.ipynb` (carry forward):** (a) decoding params are mT5
   hand-me-downs — `min_new_tokens` 70–84 were tuned for mT5 *under*-generation but Qwen *over*-generates
   (ratios up to 1.30) → re-tune per subset; (b) batch-subset bug: `kw = _SUBSET_GEN_KWARGS.get(bs[0])`
   applies the first row's params to the whole batch → wrong at subset boundaries (sort by subset / per-item);
   (c) inference input truncation 256 vs train 512; (d) repo notebook shows a 4-Eng template but the run
   used 6 subsets + a newer inference cell — disk copy is behind the executed run.

### Current State
- ✅ **NEW LB-CONFIRMED BEST: merged submission 0.416759** (+0.138 over EXP-1b's 0.2788).
  `submissions/submission_merged_AQ14B+mT5_0.27.csv` = AfriqueQwen-14B's 6 subsets + mT5 0.27 for Aka/Lug.
  Components: Rouge 1 F1 0.3812, Rouge LF1 0.2731, LLM Judge 0.6718 (LLM Judge drove the biggest gain, +0.25).
- AfriqueQwen-14B is now proven on the board, not just val. mT5 EXP-1b superseded.
- Aka_Gha + Lug_Uga in the merged file are still the **old mT5 0.27 outputs** (AfriqueQwen doesn't cover them) — the current floor.
- Amharic remains weak on the 14B run too (0.038 val) — data problem, not architecture.

### What's Next
- [ ] **Replace Aka_Gha + Lug_Uga** with a model that covers them (these are the merged file's floor) → biggest expected LB lift.
- [ ] Quality fixes for next AQ14B run: strip Eng_Eth template echo, raise Amharic `max_new_tokens` (34% truncated), re-tune over-generating Eng_Ken (gen/ref 1.30), reduce Eng_Uga repetition.
- [ ] Amharic upsampling (EXP-2 idea) still the only lever for Amh_Eth.
- [ ] NLLB-200 direction (06-04 research note) — candidate specifically for the Akan/Luganda gap.

### Handoff
Project pivoted from mT5 to a LoRA-fine-tuned AfriqueQwen-14B (Qwen3-14B base). The merged submission
(AQ14B 6 subsets + mT5 0.27 for Akan/Luganda) is **LB-confirmed at 0.416759 — the new best, +0.138 over
the old mT5 baseline**. Akan & Luganda are still served by the weak old mT5 outputs and are the clear
next target: get a model that covers them (AfriqueQwen does not). Per-subset quality fixes (Eng_Eth
template echo, Amharic truncation, Eng_Ken over-gen, Eng_Uga repetition) are the secondary lever.

---

## Session 1 — 2026-05-31

### What Happened
- Fixed EXP-0 NaN (bf16=True, fp16=False, eval_steps 5→300)
- **PF-2 PASSED**: mT5 CAN represent Akan — ɛ/ɔ/Ɛ/Ɔ all tokenize cleanly, round-trip lossless. EXP-4 (Akan model swap) is CANCELLED. Stay on mT5; scarcity handled by upsampling.
- **EXP-1a (3 epochs)**: LB 0.257084 | Val R1=0.1872 | Amharic nearly zero (0.0143)
- **EXP-1b (6 epochs)**: LB 0.278784 | Val R1=0.2126 | Amharic still near zero (0.0234) — new best
- Loss still declining at epoch 6 → model not saturated, more epochs likely help
- Akan is surprisingly strong (val R1 ~0.32–0.36) despite no mT5 pretraining

### Current State
- **Best checkpoint**: EXP-1b (6 epochs), LB 0.278784
- **Critical gap**: Amharic (Amh_Eth) at rouge1 ~0.023 — by far the worst subset
- **Secondary gap**: Luganda (0.1025) and the English-Kenya/Uganda subsets
- Loss still decreasing at epoch 6 — training is not saturated

### What's Next
- [ ] EXP-2: Upsample Amh_Eth + Lug_Uga (temperature ~0.3–0.5 or cap-and-replicate) on top of EXP-1b config
- [ ] EXP-1c (optional): extend to 9–10 epochs on same config to see if loss keeps falling
- [ ] EXP-5 (quick win, no retraining): decoding tuning on EXP-1b checkpoint — length_penalty 1→1.5–2.0, min_length 20–30, num_beams 4→6

### Key Numbers
| Metric | EXP-1a (3ep) | EXP-1b (6ep) | Delta |
|--------|-------------|-------------|-------|
| LB Overall | 0.2571 | 0.2788 | +0.022 |
| Rouge 1 F1 | 0.2377 | 0.2673 | +0.030 |
| LLM Judge | 0.4039 | 0.4256 | +0.022 |
| Val R1 overall | 0.1872 | 0.2126 | +0.025 |
| Val Amh_Eth R1 | 0.0143 | 0.0234 | +0.009 |

### Handoff
Two successful baselines done. Best is 6-epoch joint mT5-large (LB 0.2788). Amharic is the critical floor — rouge1 barely above zero. PF-2 confirmed no Akan vocab problem. Next priority: upsample Amharic/Luganda (EXP-2), and try decoding tuning on existing checkpoint (EXP-5, free win). Possibly extend to 9-10 epochs (EXP-1c).

---

## Session 0 — Pre-work (2025-05-25)

### What Happened
- Built initial notebook pipeline (self-contained, all code in one .ipynb)
- Hit NaN loss bug — root cause: fp16=True with mT5 (must use bf16)
- Also identified batch size too large (100 → should be 4-8)
- Created Claude Code skills system for structured iteration

### Current State
- Notebook exists but has NOT completed a successful training run
- NaN fix identified but not yet applied

### Handoff
We have a complete Kaggle notebook for fine-tuning mT5-large on multilingual health QA, but it hasn't produced a valid training run yet. The training crashes with NaN loss because mT5 needs bf16 (not fp16), and the batch size of 100 is way too large. Fix those two settings, smoke test, then run for real.

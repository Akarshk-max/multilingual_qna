# Stage 0 — Retrieval-only submission pipeline

Self-contained package. Implements the Stage-0 plan (`docs/current_plan.md`, 2026-06-11):
kNN retrieval over **train answers** (helpline FAQ data — test questions recur in train),
MBR consensus selection, per-subset routing vs the existing model outputs, and assembly of a
submission with **differentiated Target columns**. CPU-only — no GPU, no training.

## Run

```bash
pip install -r req.txt
python run_stage0.py --smoke   # ~3 min sanity check first (subsampled, NOT submittable)
python run_stage0.py           # full run, ~20-45 min CPU
```

## What it does (decisions are automatic, logged to outputs/decisions.json)

1. **EXP-R0-1** — char 3-5gram TF-IDF vs hybrid RRF(char + word TF-IDF) retrieval; adopts hybrid
   only if weighted val R1 gain > 0.005 and no subset drops > 0.01.
2. **EXP-R0-2** — top-k MBR consensus over retrieved answers (k in {3,5,10}, R1- and RL-utility
   separately, one per Target column); adopted per column if > top-1 copy + 0.01.
3. **EXP-R0-3** — per-subset routing (retrieval vs model output, per column) + low-confidence
   fallback to model answers (tau in {0.3,0.4,0.5} over best char-sim). Aka_Gha has no per-row
   model val preds, so it is retrieval-only (retrieval wins it on val anyway).
4. **EXP-R0-4** — builds `outputs/submission_stage0_retrieval.csv`:
   - `TargetR1F1` = R1-optimized retrieval (or model answer where routed/fallback)
   - `TargetRLF1` = RL-optimized retrieval (same routing logic)
   - `TargetLLM`  = **unchanged** from the LB-best 0.425615 file (protects Judge 0.6922)
   - `Amh_Eth` rows = model answers in all three columns (ROUGE is a metric artifact for Ge'ez)
   Audits row count / ID order / empties before writing; audit failure exits nonzero.

## Reference numbers

- Current LB best: **0.425615** (R1F1 0.3872, RLF1 0.2767, Judge 0.6922).
- Top-1 char-TF-IDF copy baseline (pre-measured): weighted val R1 **0.4661**.
- The console prints final weighted val R1/RL for the assembled columns — compare against the
  comparators above before submitting.

## Outputs (`outputs/`)

- `submission_stage0_retrieval.csv` — submit this if audit passes and val numbers look right
- `decisions.json` — every adopted config + criteria values
- `audit_report.txt` — submission integrity checks

## Bundled data

- `data/Train.csv`, `Val.csv`, `Test.csv`, `SampleSubmission.csv` — competition data
- `data/model_preds/aq14b_val_predictions.csv` — AfriqueQwen-14B run-2 per-row val preds (6 subsets)
- `data/model_preds/sunbird_luganda_val.csv` — Sunbird-32B Luganda val preds (order-aligned to Val.csv)
- `data/model_preds/submission_merged_best.csv` — the LB-best 0.425615 file (TargetLLM source + test-side model fallback)

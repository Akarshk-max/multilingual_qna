# Multilingual Health QA — Under-Represented African Languages

Competition solution for generative health question-answering across **5 languages / 8 language-country
subsets** (English ×4 countries, Akan/Twi, Amharic, Luganda, Swahili), on maternal, sexual and
reproductive-health helpline data.

**Leaderboard score improved 0.257084 → 0.64484 (2.51×) across 11 confirmed submissions.**

> **Note:** the competition dataset, all submission files, model checkpoints and embedding caches are
> **not included** in this repository (competition data is not redistributable, and the LoRA adapter is
> ~490 MB). What is here is the full pipeline code, every experiment notebook, and the complete
> experiment logs with per-experiment metrics.

---

## Scoring metric

The competition score is a fixed weighted mean, reverse-engineered from submission feedback and verified
to reproduce **all 11 leaderboard scores to 6 decimal places**:

```
LB = 0.37 · ROUGE-1 F1  +  0.37 · ROUGE-L F1  +  0.26 · LLM-as-Judge
```

Knowing the exact weights made it possible to forecast the leaderboard gain of a candidate change before
spending a submission, and to run each submission as a single-variable controlled experiment.

## Results

| # | Experiment | Key change | **LB** | Δ |
|---|---|---|---|---|
| 1a | mT5-large, 3 epochs | bf16 baseline (fp16 → NaN) | 0.257084 | — |
| 1b | mT5-large, 6 epochs | epochs 3 → 6 | 0.278784 | +0.0217 |
| M1 | **AfriqueQwen-14B + LoRA** | seq2seq → decoder-only 14B | 0.416759 | **+0.1380** |
| M2 | + Sunbird-32B (Luganda) | per-language model routing | 0.425615 | +0.0089 |
| R0 | **Stage-0: char TF-IDF top-1 copy** | generation → retrieval | 0.519238 | **+0.0936** |
| R1 | **Stage-1: BGE-M3 dense retrieval** | lexical → dense | 0.574257 | **+0.0550** |
| 1b-sel | Stage-1b: learned candidate ranker | top-1 → supervised selection | 0.583100 | +0.0088 |
| 3-lug | Luganda translation pivot | native embed → translate-pivot | 0.591092 | +0.0080 |
| 3-aka | Akan translation pivot + ranker | Google Translate over NLLB | 0.594718 | +0.0036 |
| — | All 3 target columns identical | judge column ← copied human answer | 0.619392 | **+0.0247** |
| **final** | **Swahili dense pivot** | Swa char copy → pivot copy | **0.64484** | **+0.0255** |

Final components: ROUGE-1 F1 **0.6292** · ROUGE-L F1 **0.5518** · LLM Judge **0.7995**.

## Approach

The project began as a fine-tuning problem and was re-diagnosed as a **retrieval** problem.

A short CPU-only diagnostic ([`src/knn_copy_diagnostic.py`](src/knn_copy_diagnostic.py)) retrieved the
nearest *training* question for each validation question and simply copied its answer. That zero-model
baseline beat a fine-tuned 14B model on **5 of 7** ROUGE-scored subsets — on Luganda by 2.4×. The data is
recurring-FAQ helpline content (25–28% near-duplicate questions on some subsets), so the nearest training
answer is often close to the reference, while a generator produces semantically-correct-but-lexically-
different text that ROUGE penalises.

The final system routes per subset:

```
                    ┌── retrieval branch (78.9% of test rows) ──────────────────┐
Question ──────────►│ BGE-M3 dense encode → exact cosine → top-3               │
                    │ → HistGradientBoosting ranker → copy NATIVE human answer │
                    └──────────────────────────────────────────────────────────┘
                    ┌── generation branch (21.1%: Eng_Gha, Amharic) ───────────┐
                    │ AfriqueQwen-14B (Qwen3-14B-Base + African CPT) + LoRA    │
                    │ r=32/α=64, bf16, per-subset beam decoding                │
                    └──────────────────────────────────────────────────────────┘
```

### Translation-pivot retrieval (low-resource languages)

Off-the-shelf BGE-M3 embeddings **lost to character n-grams on Luganda** (0.4969 vs 0.5728) — the signature
of a mis-fit embedder rather than a missing language. The fix: translate the **question** into English,
match in the embedding space where the encoder is strong, then copy back the **native-language answer**
(translation improves the *match*, never the output — the reference is in the source language).

| Subset | char copy | dense native | **dense pivot** | val ROUGE-1 gain |
|---|---|---|---|---|
| Swa_Ken | 0.6756 | 0.8510 | **0.8744** | +0.199 |
| Lug_Uga | 0.5728 | 0.4969 | **0.6433** | +0.106 |
| Aka_Gha | 0.3863 | 0.3872 | **0.4015** | +0.015 |

### Learned candidate selection

The oracle over the retrieved top-3 scored 0.7153 vs 0.6264 for top-1 — ~0.089 of pure *selection*
headroom. Training labels were built **leave-self-out on the training split** (for a training question you
can compute which candidate actually scores best), then two `HistGradientBoostingRegressor`s were fit on 10
reference-free features (`rank`, `dense_sim`, `char_sim`, gaps to best, `ans_words`, `len_dev`,
`ans_centroid_sim`, `q_ans_sim`, …).

Result: **+0.0246 ROUGE-1 / +0.0261 ROUGE-L**, capturing ~28% of the oracle gap.
**Minimum Bayes Risk consensus lost** (−0.0156 / −0.0176, worst-subset drops up to 0.19) — consensus is the
wrong tool when the candidates are distinct fluent human answers rather than noisy samples of one
distribution.

### The Amharic "floor" was a metric artifact

Amharic ROUGE sat near 0.03 across every model. The cause was not the model or the data — the official
`rouge_score` tokenizer maps everything outside `[a-z0-9]` to whitespace, so **Ge'ez script is deleted
before scoring**. A *perfect* Amharic answer scores ROUGE-1 = 0.0, and two unrelated Amharic sentences
sharing only the token "HPV" score 1.0. On Amharic rows 74% of the weight is therefore unwinnable for every
competitor. A planned Amharic upsampling workstream was cancelled on this basis and the subset re-scoped to
the semantic-judge component only.

## Method

- **Pre-registered adoption criteria** on every experiment — adopt only if weighted gain ≥ +0.005 **and**
  no subset drops > 0.01 — evaluated automatically and written to `decisions.json` files.
- **Single-variable submissions**: each build changed exactly one subset/column and was audited before
  upload (row count, ID order, empty cells, unintended diffs). The judge component came back
  **bit-identical at 0.6941 across five consecutive submissions**, proving the isolation held.
- **Validation → leaderboard offset stayed at −0.01 to −0.02 across five submissions**, which is what
  justified trusting validation as a predictor.
- **CPU tokenizer audits before GPU spend** — found that `MAX_SEQ_LEN=512` was truncating 14.2% of Luganda
  training answers *and overwriting the cut point with EOS*, i.e. actively teaching the model to stop
  mid-answer (Luganda fragments at 3.30 tokens/word, ~3× English).

## What did not work

| Approach | Outcome |
|---|---|
| MBR consensus over retrieved candidates | Lost **3 times** (lexical and embedding utilities, two candidate pools) |
| RRF score fusion (dense + char ± BM25) | Lost **twice** — fusing a weaker arm dilutes a stronger one |
| BM25 | +0.0016 gain, below the +0.005 adoption bar |
| English RAFT (retrieved exemplars in-prompt + LoRA) | Lost on **all 4** English subsets (gen/ref length ratio 1.18–1.58) |
| NLLB-200-3.3B for Akan translation | 12.4% of "English" outputs retained Akan characters; Google Translate: 0% |
| fp16 with mT5 | NaN loss from step 0 |

## Repository layout

```
src/knn_copy_diagnostic.py      the diagnostic that reframed the project
stage0_retrieval/               char TF-IDF retrieval + routing + τ-fallback
stage1_hybrid/                  char vs BM25 vs BGE-M3 dense vs RRF bake-off
stage1b_raft/                   selection lab — 7 selectors incl. the learned ranker
stage2_raft_build/              RAFT exemplar dataset builder + English RAFT run
stage3_multiling/               non-English dense retrieval + translation pivot
swahili_fixes/ notebooks/akan_fixes/ notebooks/luganda_fixes/
                                per-language retrieval + translation pipelines
notebooks/                      training notebooks (mT5, AfriqueQwen-14B, Sunflower-32B)
docs/                           experiment tracker, session log, plans, research notes
```

`docs/experiment_tracker.md` records every experiment with full configuration and metrics;
`docs/research_notes.md` contains the research sessions, including the ones that overturned earlier
conclusions.

## Models used

| Model | Role |
|---|---|
| `google/mt5-large` (1.2B) | initial baseline, full fine-tune |
| `McGill-NLP/AfriqueQwen-14B` | primary generator — Qwen3-14B-Base + African continued pretraining, LoRA |
| Sunbird / Sunflower-32B | Luganda generation, and Luganda→English translation |
| `BAAI/bge-m3` | retrieval encoder (off-the-shelf) |
| `facebook/nllb-200-3.3B` | Akan→English translation (evaluated, not adopted) |
| `sklearn` HistGradientBoosting | retrieved-candidate ranker |

## Reproducing

Training and inference ran in Kaggle GPU notebooks (offline: pip wheels installed `--no-index`, models
loaded with `local_files_only=True`; the 14B/32B checkpoints were symlink-merged from multi-part Kaggle
datasets to stay under the 20 GB working quota). The `stage*/run_*.py` scripts are CPU-only and runnable
locally given the competition CSVs placed in `src/data/`.

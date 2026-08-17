# ITU Multilingual Health QA Competition — Claude Code Guide

## Project Overview

This is a Kaggle competition for fine-tuning LLMs on multilingual health QA data across African languages (Akan, Amharic, Luganda, Swahili, English). The goal is to generate answers to maternal/sexual/reproductive health questions that maximize ROUGE + semantic similarity against reference answers.

## Key Facts

- **Model**: mT5-large (1.2B params) baseline, potentially Aya-101 (13B) later
- **Languages**: Eng_Uga (7624), Aka_Gha (4455), Eng_Gha (4443), Eng_Eth (3915), Lug_Uga (3383), Eng_Ken (2080), Swa_Ken (2070), Amh_Eth (1845)
- **Low-resource**: Akan, Luganda, Amharic (smallest subsets, worst pretrained coverage)
- **Metric**: ROUGE-1, ROUGE-2, ROUGE-L + semantic similarity (LLM-based)
- **Runtime**: Kaggle notebooks with GPU (RTX Pro 6000 / T4 / P100)
- **Critical constraint**: mT5 MUST use bf16, NOT fp16 (causes NaN loss)

## Workflow

Every work session follows this loop. Use the corresponding skill file for each phase:

1. **Resume** → `skills/summarize.md` — Read logs, catch up on where we left off
2. **Research** → `skills/research.md` — Brainstorm ideas, explore approaches
3. **Plan** → `skills/plan.md` — Create actionable experiment plan
4. **Execute** → `skills/execute.md` — Write/modify code for Kaggle
5. **Track** → `skills/experiment-tracking.md` — Log results, compare runs
6. **Debug** → `skills/debug.md` — Diagnose failures (NaN, OOM, bad scores)
7. **Document** → `skills/document.md` — Wrap up session, update all logs

## File Structure

```
project/
├── .claude/
│   ├── CLAUDE.md              ← You are here
│   └── skills/                ← Skill files
├── notebooks/
│   └── main_pipeline.ipynb    ← The Kaggle notebook
├── docs/
│   ├── session_log.md         ← Running log of all sessions
│   ├── experiment_tracker.md  ← All experiment results
│   ├── current_plan.md        ← Active experiment plan
│   └── research_notes.md      ← Ideas and findings
└── src/                       ← Reusable code modules (if any)
```

## Standing Rules

- NEVER use fp16 with mT5. Always bf16=True, fp16=False.
- All code must be Kaggle-compatible (paths under /kaggle/input, /kaggle/working).
- Keep batch sizes conservative. Start small (2-4), scale up only after confirming stability.
- Every experiment must be logged in experiment_tracker.md before starting the next one.
- When resuming, ALWAYS read session_log.md and experiment_tracker.md first.
- The competition metric is text overlap with reference — optimize for ROUGE, not medical accuracy.

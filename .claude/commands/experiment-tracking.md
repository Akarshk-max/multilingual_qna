# Skill: Experiment Tracking

## When to Use
- IMMEDIATELY after every experiment completes (successful or failed)
- When comparing results across experiments
- When deciding what to try next

## Purpose
Maintain a single source of truth for all experiment results. Without this, you WILL forget what you tried, what worked, and what the exact config was. This is the most important document in the project.

## Procedure

### Step 1: Log the Experiment
Update `docs/experiment_tracker.md` with a new entry:

```markdown
## EXP-[N]: [Descriptive Name]
**Date**: [YYYY-MM-DD]
**Status**: ✅ Success / ❌ Failed / ⚠️ Partial

### Config
| Parameter | Value |
|-----------|-------|
| model | google/mt5-large |
| learning_rate | 3e-5 |
| batch_size (effective) | 16 (4 × 4 accum) |
| epochs | 5 |
| warmup_steps | 500 |
| bf16 | True |
| max_input_length | 512 |
| max_target_length | 256 |
| generation_num_beams | 4 |
| [CHANGED PARAM] | [NEW VALUE] ← CHANGED from [OLD] |

### Results — Validation
| Subset | ROUGE-1 | ROUGE-2 | ROUGE-L | n_samples |
|--------|---------|---------|---------|-----------|
| Eng_Uga | | | | |
| Aka_Gha | | | | |
| Eng_Gha | | | | |
| Eng_Eth | | | | |
| Lug_Uga | | | | |
| Eng_Ken | | | | |
| Swa_Ken | | | | |
| Amh_Eth | | | | |
| **Overall** | | | | |

### Leaderboard
- **Public LB score**: [if submitted]
- **LB position**: [rank / total]

### What Changed vs Previous Best
- [Describe the one thing that was different]
- [Did it help? By how much?]

### Observations
- [Training loss curve behavior]
- [Any anomalies (spikes, plateaus, NaN)]
- [Which languages improved/degraded most]
- [Time taken]

### Decision
- [Keep as new baseline? / Revert? / Partially adopt?]
```

### Step 2: Update the Leaderboard Table
Maintain a running comparison table at the TOP of experiment_tracker.md:

```markdown
# Experiment Tracker — ITU Multilingual Health QA

## Quick Comparison (sorted by Overall ROUGE-1)

| # | Experiment | Overall R1 | Eng | Swa | Amh | Aka | Lug | LB | Status |
|---|-----------|-----------|-----|-----|-----|-----|-----|----|--------|
| 3 | curriculum | 0.42 | 0.51 | 0.40 | 0.35 | 0.32 | 0.30 | 0.38 | ✅ best |
| 1 | baseline | 0.38 | 0.48 | 0.36 | 0.30 | 0.28 | 0.25 | 0.34 | ✅ |
| 2 | high_lr | 0.35 | 0.44 | 0.33 | 0.28 | 0.26 | 0.24 | — | ❌ worse |

## Current Best Config
[Copy the full config of the best experiment here for quick reference]
```

### Step 3: Analyze Trends
After 3+ experiments, look for patterns:

```markdown
### Trend Analysis
- **What consistently helps**: [e.g., more epochs, lower LR]
- **What consistently hurts**: [e.g., large batch size]
- **Biggest gap**: [Which language is furthest from English performance]
- **Diminishing returns**: [Is the last improvement < 0.5 points?]
- **CV-LB correlation**: [Does local ROUGE track leaderboard? By how much?]
```

## Rules
- Log EVERY experiment, even failures. "We tried X and it made things worse" is valuable data.
- Record the FULL config, not just what changed. Future-you won't remember the baseline values.
- If an experiment crashed (OOM, NaN), still log it with status ❌ and the failure reason.
- Never rely on memory. If it's not in this file, it didn't happen.
- Update the comparison table IMMEDIATELY after each experiment, not "later."
- Track CV-LB gap: if your local score is 0.42 but LB is 0.34, your validation split may not be representative.

## Failed Experiment Template (quick version)
```markdown
## EXP-[N]: [Name]
**Date**: [DATE] | **Status**: ❌ Failed
**What changed**: [parameter]
**Failure**: [NaN loss / OOM / score dropped from X to Y]
**Root cause**: [if known]
**Lesson**: [what to avoid next time]
```

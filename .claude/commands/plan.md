# Skill: Plan

## When to Use
- After Research/Brainstorm, before any Execution
- After reviewing results from the last experiment
- When the user asks "what should we do next"

## Purpose
Convert research ideas into a concrete, ordered experiment plan with success criteria and rollback conditions. One change at a time, measured against a fixed baseline.

## Procedure

### Step 1: Review Inputs
Before planning, confirm you have:

```
✓ Current best score (from experiment_tracker.md)
✓ Per-language breakdown (which languages are weakest)
✓ Research notes (what ideas are on the table)
✓ Time/compute budget (how many experiments can we afford)
✓ Leaderboard position (if known)
```

### Step 2: Write the Experiment Plan
Create/update `docs/current_plan.md`:

```markdown
## Experiment Plan — [DATE]

### Baseline Reference
- **Best experiment**: [name]
- **Overall ROUGE-1**: [score]
- **Per-language**: Eng=[x], Swa=[x], Amh=[x], Aka=[x], Lug=[x]
- **LB score**: [if known]

### Experiment Queue (ordered by priority)

#### EXP-[N]: [Descriptive Name]
- **Hypothesis**: [What we expect to happen and why]
- **Change**: [EXACTLY one thing that's different from baseline]
- **Config diff**:
  ```
  - bf16: True → True (no change)
  - learning_rate: 3e-5 → 1e-4 (CHANGED)
  ```
- **Success criterion**: Overall ROUGE-1 > [baseline + threshold]
- **Failure criterion**: ROUGE-1 drops > 2 points OR any language drops > 5 points
- **Estimated time**: [hours]
- **Rollback**: If fails, revert to [previous best config]

#### EXP-[N+1]: [Next Experiment]
...

### Decision Tree
After EXP-[N]:
- If ROUGE-1 improves → adopt as new baseline, proceed to EXP-[N+1]
- If ROUGE-1 flat → check per-language (maybe it helped low-resource but hurt high-resource)
- If ROUGE-1 drops → rollback, skip to EXP-[N+1] with original baseline

### Not Doing (and why)
- [Idea X]: Too risky / not enough time / already tried
```

### Step 3: Validate the Plan
Self-check before executing:

```
□ Is each experiment changing EXACTLY ONE variable?
□ Do I have a clear baseline to compare against?
□ Are success/failure criteria defined BEFORE running?
□ Is the order correct (quick wins first, risky bets last)?
□ Does estimated time fit within available compute budget?
□ Am I measuring with the SAME validation split every time?
```

### Step 4: Get User Confirmation
Present the plan and ask:
- "Does this priority order make sense?"
- "How much GPU time do we have for this session?"
- "Any constraints I should know about?"

## Rules
- NEVER plan more than 3-5 experiments per session. Focus beats breadth.
- NEVER change two things at once. If LR change + data augmentation both seem good, they are TWO separate experiments.
- ALWAYS define success criteria BEFORE running. Post-hoc rationalization is the enemy.
- If an experiment fails, log WHY it failed before moving on.
- The plan is a living document — update it as results come in.
- Prioritize experiments that help the WEAKEST languages (Akan, Luganda, Amharic) since the metric likely weights all subsets.

## Common Experiment Sequences for This Competition

### Early Stage (getting a working baseline)
1. Fix NaN (bf16) → get any finite score
2. Tune batch size + LR → find stable config
3. Add proper eval → confirm ROUGE tracks locally

### Mid Stage (improving the baseline)
1. Try curriculum learning (English-first → multilingual)
2. Try upsampling low-resource languages
3. Try different input formats (with/without language tags)
4. Increase epochs (3 → 5 → 8)

### Late Stage (squeezing points)
1. Ensemble multiple checkpoints
2. Per-language generation parameter tuning
3. Post-processing refinement
4. Try a second model architecture for ensemble

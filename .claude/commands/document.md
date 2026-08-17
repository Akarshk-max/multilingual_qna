# Skill: Document

## When to Use
At the END of every work session, before closing. This is non-negotiable — skipping this means the next session starts blind.

## Purpose
Capture everything that happened so the next session (tomorrow, next week, or with a different Claude instance) can resume instantly.

## Procedure

### Step 1: Update Session Log
Append to `docs/session_log.md`:

```markdown
---

## Session [N] — [DATE]

### Duration
[Approximate time spent]

### What We Did
1. [Action 1 — what was tried]
2. [Action 2 — what was tried]
3. [Action 3 — what was tried]

### Key Results
- [Most important finding or score]
- [Surprises or unexpected behavior]

### Current Best
- **Experiment**: EXP-[N]
- **Overall ROUGE-1**: [score]
- **LB Score**: [if submitted]
- **LB Rank**: [if known]

### What's Next
- [ ] [Specific next action 1]
- [ ] [Specific next action 2]
- [ ] [Specific next action 3]

### Blockers / Open Issues
- [Anything unresolved]

### State of the Code
- **Notebook**: [clean / has debug cells to remove / needs refactor]
- **Last saved version**: [Kaggle version number if applicable]
- **Checkpoint location**: [path to best model checkpoint]
```

### Step 2: Update Experiment Tracker
Ensure `docs/experiment_tracker.md` has entries for ALL experiments run this session, including failed ones. Use the experiment-tracking skill format.

### Step 3: Update Current Plan
Revise `docs/current_plan.md`:
- Mark completed experiments as done
- Update the next experiment based on today's results
- Remove experiments that are no longer relevant
- Add new experiments discovered during this session

### Step 4: Save Research Notes
If any research or brainstorming happened, ensure `docs/research_notes.md` is updated with:
- Ideas explored
- Ideas rejected (and why)
- New ideas generated from today's results

### Step 5: Clean Up
- Remove scratch/debug cells from notebook
- Save the notebook version on Kaggle
- Verify submission.csv was generated (if applicable)
- Check that model checkpoints are saved and accessible

### Step 6: Write the Handoff Note
At the very bottom of the session log entry, write a "cold start" paragraph — assume the person reading this has ZERO context:

```markdown
### Handoff
[2-3 sentences that someone with no context could read and understand exactly 
where we are, what's working, what's not, and what to do next. 
This is the most important paragraph in the entire document.]
```

## Document Templates

### Initial Session Log (create if doesn't exist)
```markdown
# Session Log — ITU Multilingual Health QA Competition

## Competition Info
- **Platform**: Kaggle
- **Deadline**: [DATE]
- **Metric**: ROUGE-1 + ROUGE-2 + ROUGE-L + Semantic Similarity
- **Team**: [name]

---

## Session 1 — [DATE]
...
```

### Initial Experiment Tracker (create if doesn't exist)
```markdown
# Experiment Tracker — ITU Multilingual Health QA

## Quick Comparison
| # | Experiment | Overall R1 | Eng | Swa | Amh | Aka | Lug | LB | Status |
|---|-----------|-----------|-----|-----|-----|-----|-----|----|--------|
| — | — | — | — | — | — | — | — | — | — |

## Current Best Config
[Not yet established]

---

## Detailed Experiment Logs
[No experiments yet]
```

### Initial Research Notes (create if doesn't exist)
```markdown
# Research Notes — ITU Multilingual Health QA

## Key Insights
[Running list of things we've learned about this problem]

---

## Research Sessions
[No sessions yet]
```

## Rules
- Documentation happens at END of session, not "later" or "tomorrow." It takes 5 minutes now vs 30 minutes of confusion later.
- The handoff note is the most important thing you write. Optimize for a stranger picking this up.
- If the session was just debugging and nothing worked, STILL document it. "Spent 2 hours debugging NaN, root cause was fp16" prevents the next session from repeating it.
- Keep the session log append-only. Never edit previous sessions (except to fix typos).
- If you ran out of time mid-experiment, document exactly where it stopped and whether the checkpoint is usable.

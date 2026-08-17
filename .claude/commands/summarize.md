# Skill: Summarize / Resume

## When to Use
At the START of every work session, before doing anything else.

## Purpose
Reconstruct full project context so we can pick up exactly where we left off. This prevents repeated work, forgotten experiments, and losing track of what's been tried.

## Procedure

### Step 1: Read State Files
Read these files in order. If any don't exist yet, note that and skip.

```
docs/session_log.md          → What happened last time
docs/experiment_tracker.md   → All results so far
docs/current_plan.md         → What we planned to do next
docs/research_notes.md       → Ideas in the pipeline
```

### Step 2: Produce a Status Brief
After reading, produce a structured summary:

```markdown
## Session Resume — [DATE]

### Where We Left Off
[Last session's final state — what was running, what was the last result]

### Best Results So Far
| Experiment | Overall ROUGE-1 | Worst Language | Notes |
|------------|-----------------|----------------|-------|
| ...        | ...             | ...            | ...   |

### Active Plan
[What current_plan.md says we should do next]

### Open Questions
[Unresolved issues, things to investigate]

### Blockers
[Anything that was broken or stuck]
```

### Step 3: Confirm Direction
Present the summary and ask:
- "Should we continue with the planned next experiment?"
- "Or has anything changed (new ideas, leaderboard movement, time pressure)?"

## Rules
- Do NOT skip this step even if the user says "let's just keep going"
- If session_log.md doesn't exist, ask the user to brief you verbally and create it
- If experiment_tracker.md is empty, that's fine — we're starting fresh
- Always check if the last experiment actually finished or was interrupted
- Note the current leaderboard position if the user mentions it

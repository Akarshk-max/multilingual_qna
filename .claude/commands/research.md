# Skill: Research / Brainstorm

## When to Use
- After resuming, before planning the next experiment
- When current approaches plateau (ROUGE stops improving)
- When the user says "what else can we try" or "I'm stuck"
- When a new idea or paper comes up

## Purpose
Generate and evaluate candidate ideas BEFORE committing GPU hours to them. Cheap thinking saves expensive compute.

## Procedure

### Step 1: Frame the Problem
State clearly what we're trying to improve:

```markdown
## Research Focus
- **Current best**: [ROUGE-1 score, which experiment]
- **Weakest area**: [Which language/subset is dragging us down]
- **Constraint**: [Time remaining, GPU budget, Kaggle limits]
- **Goal**: [Target score or specific improvement]
```

### Step 2: Generate Ideas Across the Levers
For each lever, brainstorm at least 2-3 concrete ideas:

**Model Lever**
- Different base models (mT5-large → Aya-101, AfriTeVa V2, NLLB)
- Model size tradeoffs (smaller model + more epochs vs larger model + fewer)
- Ensemble strategies (which models fail differently?)

**Data Lever**
- Augmentation (back-translation, paraphrasing, synonym replacement)
- External data (other health QA datasets, translation pairs)
- Upsampling/downsampling per language
- Input format changes (different prompt templates, with/without tags)
- Data cleaning improvements

**Training Lever**
- Curriculum learning (English first → multilingual)
- Multi-stage fine-tuning
- Learning rate schedules (cosine vs linear, different warmup)
- Language-balanced sampling (temperature sampling)
- Longer/shorter training
- Different effective batch sizes

**Inference Lever**
- Beam width tuning (4 vs 6 vs 8)
- Length penalty per language
- Constrained decoding
- Post-processing improvements
- Retrieval-augmented generation (find similar training QA)
- Translate-generate-translate-back pipeline for low-resource

**Metric-Specific Lever**
- Optimize directly for ROUGE (what phrasing patterns score highest?)
- Analyze reference answer style per language (length, structure)
- Different predictions per metric column (TargetRLF1 vs TargetR1F1 vs TargetLLM)

### Step 3: Evaluate Ideas (Before Running Them)
For each idea, quickly assess:

```markdown
| Idea | Expected Gain | Effort | Risk | Priority |
|------|---------------|--------|------|----------|
| ...  | Low/Med/High  | Hours  | ...  | 1-5      |
```

**Priority criteria:**
- High expected gain + low effort = do first
- High expected gain + high effort = do if time allows
- Low expected gain = skip unless everything else is tried
- High risk of breaking things = needs smoke test first

### Step 4: Write Up
Append findings to `docs/research_notes.md`:

```markdown
## Research Session — [DATE]

### Context
[What prompted this research]

### Ideas Explored
[List with assessments]

### Recommended Next Experiments
1. [Highest priority idea with specific implementation plan]
2. [Second priority]
3. [Third priority]

### Rejected Ideas (and why)
[So we don't revisit them later]
```

## Rules
- Never jump straight to coding from research. Always go through Plan first.
- Keep research notes even for rejected ideas — "we already tried X" is valuable.
- When stuck, look at what the TOP submissions on similar competitions did.
- Consider what's unique about THIS competition (African languages, health domain, metric).
- Always ask: "Is this a data problem, a model problem, or a metric problem?"

## Competition-Specific Research Areas
These are particularly high-value for this competition:

1. **Cross-lingual transfer**: How much does English training help Akan/Luganda?
2. **Domain vocabulary**: Health terms are a small set — can we exploit this?
3. **Reference answer patterns**: Do references follow a template per language?
4. **Translation pipeline**: For Akan/Luganda, is translate→answer→translate-back viable?
5. **Per-language generation params**: Should beam width or length penalty differ by language?

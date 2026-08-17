# Skill: Execute

## When to Use
After a Plan is confirmed, to implement and run the next experiment.

## Purpose
Translate the experiment plan into working Kaggle notebook code. Every code change must be minimal, targeted, and reversible.

## Kaggle Environment Constraints

### Paths
```python
# READ-ONLY — competition data and uploaded datasets
/kaggle/input/                          # All input datasets
/kaggle/input/<competition-slug>/       # Competition CSVs (Train.csv, Val.csv, Test.csv)
/kaggle/input/<dataset-slug>/           # Any attached datasets (model weights, wheels)

# WRITABLE — your working directory
/kaggle/working/                        # All outputs go here
/kaggle/working/outputs/                # Model checkpoints, logs
/kaggle/working/processed_data/         # Preprocessed HF datasets
/kaggle/working/submission.csv          # Final submission file
/kaggle/working/hf_cache/               # HuggingFace model cache
```

### GPU Constraints
```
T4:          16 GB VRAM — batch 2, grad accum 8
P100:        16 GB VRAM — batch 2, grad accum 8
V100:        16 GB VRAM — batch 2-4, grad accum 4-8
A100:        40 GB VRAM — batch 4-8, grad accum 2-4
RTX Pro 6000: 96 GB VRAM — batch 8-16, grad accum 1-2 (but be conservative)
```

### Session Limits
- Kaggle GPU notebooks: 30 hours/week (can extend with phone verification)
- Max notebook runtime: 12 hours per session
- Internet access: must be enabled for first run (model download), can be disabled after caching
- Output size limit: 20 GB

### mT5-Specific Rules (CRITICAL)
```python
# ALWAYS use these settings for mT5:
fp16 = False          # NEVER True — causes NaN loss
bf16 = True           # Use this instead (if GPU supports it, check with torch.cuda.is_bf16_supported())
                      # If bf16 not supported (T4), use fp32 (slower but stable)

# Gradient checkpointing — ALWAYS enable for mT5-large
model.gradient_checkpointing_enable()
model.config.use_cache = False  # Required when gradient checkpointing is on
```

## Execution Procedure

### Step 1: Identify the Exact Change
From `docs/current_plan.md`, extract the SINGLE variable being changed:

```markdown
## Executing: EXP-[N] — [Name]
- **What changes**: [exactly one thing]
- **What stays the same**: [everything else]
```

### Step 2: Locate the Code to Modify
Find the specific cell(s) in the notebook that need to change. Common locations:

```
Cell 1  — Config toggles (SMOKE, CSV names)
Cell 5  — Package installation
Cell 8  — Common utilities (clean_text, format functions)
Cell 9  — Data preprocessing (augmentation, formatting)
Cell 11 — Model setup (model choice, tokenizer)
Cell 12 — Tokenization (max lengths)
Cell 13 — Training config (LR, batch size, epochs, bf16)
Cell 14 — Training loop (callbacks, trainer class)
Cell 15 — Evaluation (metrics computation)
Cell 16 — Inference (generation params, post-processing)
```

### Step 3: Make the Change
Rules for code changes:
- Change the MINIMUM amount of code needed
- Add a comment marking what was changed and why:
  ```python
  # EXP-7: Changed from 3e-5 to 1e-4 (testing higher LR)
  learning_rate = 1e-4
  ```
- Keep the old value in a comment so you can rollback:
  ```python
  # learning_rate = 3e-5  # EXP-6 baseline value
  learning_rate = 1e-4    # EXP-7 change
  ```

### Step 4: Pre-flight Checks
Before running, verify:

```
□ SMOKE test first? (If changing something risky, set SMOKE=True, max_steps=40)
□ bf16=True, fp16=False? (ALWAYS check this)
□ Batch size fits GPU? (check constraint table above)
□ eval_steps reasonable? (not too frequent, not too rare)
□ Output dir different from previous experiment? (don't overwrite)
□ Validation split unchanged? (same data for fair comparison)
```

### Step 5: Run and Monitor
Watch for:
- **First 10 steps**: Loss should be a real number (not NaN, not inf), typically 5-15 for mT5
- **First 50 steps**: Loss should be decreasing
- **First eval**: ROUGE scores should be > 0 (even if low)

Red flags that mean STOP IMMEDIATELY:
- Loss = NaN → fp16 problem or data issue
- Loss = 0.0 → label leakage or data collator bug
- Loss stuck at same value → learning rate too low or frozen params
- CUDA OOM → reduce batch size
- ROUGE = 0.0 on eval → generation is broken (check predict_with_generate=True)

### Step 6: Capture Results
As soon as training finishes (or you have enough eval results):
1. Copy the key metrics
2. Log them using the `experiment-tracking.md` skill
3. Save the notebook output (Kaggle: Save Version)

## Code Templates

### Stable Training Config (copy-paste safe)
```python
training_args = Seq2SeqTrainingArguments(
    output_dir=str(OUTPUT_DIR / "exp_N"),
    num_train_epochs=5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=3e-5,
    weight_decay=0.01,
    warmup_steps=500,
    fp16=False,
    bf16=True,
    evaluation_strategy="steps",
    eval_steps=300,
    save_steps=300,
    save_total_limit=3,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="eval_rouge1",
    greater_is_better=True,
    predict_with_generate=True,
    generation_max_length=256,
    generation_num_beams=4,
    report_to=["tensorboard"],
    seed=42,
    save_safetensors=True,
)
```

### Quick Sanity Check (run before full training)
```python
# Sanity: generate from untrained model to verify pipeline works
sample_input = tokenizer("question: What are signs of pregnancy? context: <Eng_Uga>",
                         return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**sample_input, max_length=50)
print("Sanity check:", tokenizer.decode(out[0], skip_special_tokens=True))
```

## Rules
- NEVER run a full training without a smoke test first (especially after code changes)
- NEVER overwrite a previous experiment's output directory
- ALWAYS save the notebook version after a successful run
- If something breaks, STOP and switch to the Debug skill
- Keep the notebook clean — delete scratch/debug cells before saving final version

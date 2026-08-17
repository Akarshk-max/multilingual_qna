---
name: training-config-advisor
description: >
  Review and tune training hyperparameters for fine-tuning a model — epochs, batch size, gradient
  accumulation, learning rate, warmup and schedule, num_workers, precision, sequence length, and
  eval/checkpoint strategy. It first READS the real setup (dataset size, model, GPU VRAM, sequence
  lengths, current config) and runs multiple targeted web searches for the specific model's and
  library's recommended recipe, then proposes concrete, reasoned changes as diffs the user applies
  themselves — never editing code silently, and never giving generic numbers without the user's
  actual data. Use whenever the user wants help choosing or reviewing training hyperparameters,
  optimizing a training run, fixing slow or unstable training, or asks "how many epochs / what batch
  size / what learning rate / how many workers should I use."
---

# Training Config Advisor

Turn vague hyperparameter questions into reasoned, data-grounded recommendations — with the numbers,
the cited source, and a diff to apply. Advisory only: never edit the user's code; propose changes.

## Core principles

1. **No numbers in, no numbers out.** Never emit a hyperparameter without the inputs that determine
   it. Generic advice ("3 epochs, batch 32") is the failure mode. If you don't have the dataset size,
   model size, GPU VRAM, and sequence lengths, *get them first* — read the files or ask.
2. **Specific beats general.** Search for the *exact* model and library, not "LLM fine-tuning tips."
   A recipe that worked for the model the user is actually training outranks any rule of thumb.
3. **Propose, don't apply.** Output recommendations and diffs. The user applies them. Always show the
   current value beside the proposed one and the reasoning between them.
4. **One lever at a time.** Recommend changing a single variable per run where possible, so the effect
   is attributable. If an experiment tracker exists in the repo, suggest a one-line entry.
5. **Reproducibility over cleverness.** A change you can't explain or measure is not an improvement.

## Step 1 — Gather the ground truth (mandatory)

Read these from the repo/notebook/config; collect any that are missing by asking or giving the exact
command to obtain them. Do not proceed to advice until you have them:

- **Dataset:** number of training examples (and per config/class if multi-domain), and the
  distribution of input+target token lengths (p50/p95/p99). If unknown, give the tokenizer snippet to
  compute it.
- **Objective:** task type (causal LM / seq2seq generation / classification) and the eval metric
  (e.g. ROUGE). The metric shapes checkpoint selection.
- **Model:** name, parameter count, architecture, and whether full fine-tuning or PEFT/LoRA (with rank).
- **Hardware:** GPU model and VRAM, GPU count, CPU core count (for num_workers).
- **Current config:** existing values for every lever below, if any.

## Step 2 — Derive the quantities that actually drive the levers

Compute and show: effective batch size (per-device batch × grad-accumulation × num GPUs); steps per
epoch (examples ÷ effective batch); total steps for candidate epoch counts; rough activation/optimizer
memory vs. VRAM (full FT stores optimizer states ≈ several× params; LoRA stores far less). These
numbers are what make the recommendation concrete instead of generic.

## Step 3 — Search the specific recipe (multiple queries)

Run several targeted searches and read the primary sources (model card, official repo, library docs):
- `{model} fine-tuning learning rate recipe`
- `{model} LoRA fine-tuning example hyperparameters` (if PEFT)
- `{library e.g. HuggingFace Trainer} {optimizer/scheduler} defaults pitfalls`
- `{model} recommended batch size sequence length fine-tuning`
- the regime-level question only if model-specific guidance is thin (e.g. `LoRA learning rate range`).
Prefer the model authors' own guidance; note when sources disagree and why.

## Step 4 — Reason per lever (heuristics to confirm against search, not assert blindly)

- **Epochs:** small dataset → more epochs but watch overfitting; large → fewer. LoRA tolerates more
  epochs than full FT. Always pair with eval-based early stopping rather than a fixed count alone.
- **Batch size + grad accumulation:** set per-device batch to the largest that fits VRAM (from Step 2),
  then use grad accumulation to reach a sensible effective batch. Note the LR↔batch coupling.
- **Learning rate + warmup + schedule:** ranges differ sharply for full FT vs LoRA — cite the searched
  norm. Include warmup ratio and scheduler (cosine/linear) and tie LR to effective batch size.
- **num_workers:** start from CPU cores (commonly 2–4 per GPU), enable pin_memory; flag if the
  dataloader is the bottleneck and how to check.
- **Precision:** match the model's pretraining dtype — bf16 for bf16-pretrained models; warn explicitly
  that fp16 on a bf16-pretrained model risks NaNs/overflow. Defer the deep dtype audit to the
  pretrain-finetune-audit skill if a mismatch is suspected.
- **Sequence length / truncation:** set max length from the p95–p99 of the token-length distribution;
  flag if current truncation is cutting targets (which corrupts training).
- **Eval & checkpoint selection:** if the eval metric (e.g. ROUGE) differs from the training loss, warn
  that selecting "best" by eval_loss can pick the wrong checkpoint; recommend selecting on the real
  metric where feasible.

## Step 5 — Output the review

Present a table, one row per lever:

| Lever | Current | Recommended | Why (with the numbers + source) | Confidence |

Then, for each accepted recommendation, a **proposed diff** (before → after snippet) the user can
apply. End with a short **"measure first"** list for anything you couldn't ground in data, and a
suggested single-variable experiment for the next run.

## Quality bar

- Every recommended number traces to a gathered input or a cited source — nothing free-floating.
- Current vs. recommended is shown for every lever; reasoning is explicit.
- Output is diffs to apply, not edits made. No file is modified.
- Memory/throughput claims are backed by the Step-2 derivation.
- Precision recommendation matches the model's pretraining dtype.
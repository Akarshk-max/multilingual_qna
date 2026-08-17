---
name: pretrain-finetune-audit
description: >
  Audit a model's fine-tuning setup for mismatches with how the base model was pretrained — a full
  compatibility check across chat template / prompt format, tokenizer and special tokens (EOS, pad,
  BOS, turn terminators, added tokens, embedding resize), and precision/numerics (bf16 vs fp16,
  pretraining dtype), plus context length, base-vs-instruct variant, language coverage, and LoRA
  target-module naming. It READS the actual training code and model/tokenizer config, then web-searches
  the model card, the model's GitHub/paper, and open-source fine-tuning examples to learn what the
  model EXPECTS, and reports every mismatch with severity, evidence links, and a proposed fix diff the
  user applies themselves. Use whenever the user wants to check whether their fine-tuning matches the
  base model, diagnose underperforming or unstable fine-tuning, or asks if their prompt format,
  tokenizer, or precision is right for a given model.
---

# Pretrain ↔ Fine-tune Audit

Find every place the fine-tuning setup contradicts how the base model was built. The method is always
the same: establish what the model **expects** from authoritative sources, read what the code
**actually does**, and report the gap. Advisory only — propose diffs; never edit.

## Core principles

1. **Expectations come from the source of truth.** The model card, official repo, and paper define
   what the model expects. Read those before judging the code. Cite every expectation with a link.
2. **Compare, don't assume.** Every finding is `expected (with evidence)` vs. `actual (from the code)`.
   No verdict without both halves.
3. **Identify the variant first.** Base vs. instruction-tuned changes nearly everything downstream
   (chat template, special tokens, expected format). Pin this down before anything else.
4. **Severity-rank and prove it.** Mark each check ✅ aligned / ⚠️ suspect / ❌ mismatch, state the
   impact, and attach evidence. Order the report worst-first.
5. **Propose, don't apply.** Output fix diffs the user applies. No file is modified.

## Step 1 — Read the actual setup (from the repo)

Extract the real values; don't infer them:
- **Variant & model id:** exact base model string being loaded.
- **Chat/prompt construction:** how prompts are built — is `apply_chat_template` used, or a hand-rolled
  string format? Capture the exact template string in the code.
- **Tokenizer state:** `tokenizer.chat_template`, `special_tokens_map`, `eos_token`/`eos_token_id`,
  `pad_token` (and whether pad == eos), `bos_token`, any added tokens, and whether
  `resize_token_embeddings` was called if tokens were added.
- **Turn terminator:** which token the training data appends to mark the end of a response.
- **Precision:** the dtype flags in the training args (bf16/fp16) and any quantization (4-bit/8-bit).
- **Architecture/config:** `model.config.torch_dtype`, max position embeddings / context length, the
  sequence length used in training, and (if LoRA) the `target_modules` names.

## Step 2 — Establish what the model expects (multiple searches)

Read the primary sources:
- `{model} model card huggingface` → fetch it; note instruct-vs-base, chat template, special tokens,
  recommended dtype, context length, supported languages.
- `{model} github fine-tuning example` and `{model} official inference example` → how the authors
  format prompts and which terminator they use.
- `{model} paper` for pretraining dtype and tokenizer details when the card is thin.
- `{base architecture e.g. Qwen3} chat template special tokens` for the family convention.

## Step 3 — The full audit (run every check)

**A. Chat template / prompt format**
- Is the model instruction-tuned with a chat template? If so, does the code use `apply_chat_template`
  (✅) or bypass it with a raw string format (❌ — forces the adapter to relearn the I/O protocol)?
- Does the system/user/assistant structure match the model's convention?

**B. Tokenizer & special tokens**
- Does the appended turn terminator match what the model expects (e.g. `<|im_end|>` vs `</s>` vs
  `<|endoftext|>`)? A wrong/absent terminator breaks stopping behavior.
- pad vs eos handling correct, and masked properly in labels?
- If special tokens were added, were embeddings resized? If not → ❌.
- `add_special_tokens` usage consistent with whether the template already injects them (double-BOS is a
  common ⚠️).

**C. Precision & numerics**
- Does training dtype match the model's pretraining dtype? fp16 on a bf16-pretrained model → ❌ (NaN /
  overflow risk). Confirm the pretraining dtype from the card/config, don't assume.
- If quantized, is the compute dtype set coherently (e.g. bf16 compute under 4-bit)?

**D. Architecture & coverage**
- Training sequence length ≤ model context length? Truncation cutting targets?
- Base-vs-instruct: is the chosen variant the right one for the task (e.g. instruct for QA)?
- Language coverage: are the target languages actually in the model's pretraining? Flag if not.
- LoRA `target_modules`: do the names match this architecture's actual module names?

## Step 4 — Output the report

For each check, one row, worst-first:

| Check | Verdict | Expected (evidence link) | Actual (code) | Impact | Proposed fix (diff) |

Lead with a one-line headline: the single most damaging mismatch found. Close with the proposed diffs
grouped so the user can apply them in order of impact.

## Quality bar

- The base-vs-instruct variant is identified before any other verdict.
- Every verdict shows both expected (cited) and actual (from code).
- All four audit groups (A–D) are run, even if some come back ✅.
- Findings are severity-ranked, worst first, with concrete impact stated.
- Output is diffs to apply; no file is modified.
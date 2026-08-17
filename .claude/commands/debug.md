# Skill: Debug

## When to Use
- Training loss is NaN or inf
- CUDA out of memory (OOM)
- ROUGE scores are 0.0 or nonsensical
- Training is extremely slow or stuck
- Generated outputs are garbage, empty, or repetitive
- Any unexpected error during training/eval/inference

## Purpose
Systematic diagnosis. Don't guess — follow the decision tree.

## Diagnosis Decision Tree

### Loss is NaN
```
Is fp16=True?
  YES → That's the problem. Set fp16=False, bf16=True. DONE.
  NO  →
    Is learning rate > 1e-4?
      YES → Too high for mT5. Lower to 3e-5. DONE.
      NO  →
        Did it start as NaN or become NaN mid-training?
          FROM START → Check data. Are labels all -100? Is target_text empty?
          MID-TRAINING → Gradient explosion. Add max_grad_norm=1.0, reduce LR.
```

### CUDA Out of Memory
```
What's the batch size?
  > 4 on 16GB GPU → Reduce to 2, increase gradient_accumulation_steps
  > 8 on 40GB GPU → Reduce to 4
  ≤ 2 →
    Is gradient_checkpointing enabled?
      NO → Enable it: model.gradient_checkpointing_enable()
      YES →
        What's max_input_length?
          512 → Try 384
          Already reduced → Model too large for this GPU. Use LoRA or smaller model.
    
    Is it OOM during eval, not training?
      YES → Reduce per_device_eval_batch_size. Eval with beam search uses 
            ~4x memory of training (num_beams=4). Try eval_batch=1.
```

### ROUGE Scores are 0.0
```
Is predict_with_generate=True?
  NO → Set it to True. Without this, Seq2SeqTrainer uses argmax on logits,
       not actual generation. ROUGE will be meaningless.
  YES →
    Check a sample prediction:
      tokenizer.decode(predictions[0], skip_special_tokens=True)
    
    Is it empty string?
      YES → Check max_length in generate(). Check tokenizer has pad_token.
    Is it all special tokens?
      YES → skip_special_tokens=True not working. Check tokenizer config.
    Is it the input repeated?
      YES → Model hasn't learned. Check if labels are correct in data collator.
    Is it in wrong language?
      YES → Language tags may not be working. Check tokenizer.get_vocab() for tags.
```

### Training is Stuck (loss not decreasing)
```
What's the loss value?
  Very high (>10) after 500+ steps →
    Learning rate too low? Try 5e-5 or 1e-4.
    Model frozen? Check: any(p.requires_grad for p in model.parameters())
  Oscillating around same value →
    Batch size too small (high variance). Increase gradient_accumulation_steps.
    Learning rate too high. Reduce by 2-3x.
  Slowly decreasing but very slowly →
    Normal for mT5-large. May need more epochs. Be patient.
```

### Generated Outputs are Repetitive
```
"drink water drink water drink water..."
  → Set no_repeat_ngram_size=3 in generate()
  → Set repetition_penalty=1.2

Entire sentences repeated:
  → Add post-processing (deduplicate sentences)
  → Increase length_penalty to 1.5 (encourages shorter, denser output)
```

### Generated Outputs are Wrong Language
```
Model outputs English when input is Akan:
  → Language tags not in tokenizer vocab. Check:
    print("<Aka_Gha>" in tokenizer.get_vocab())  # Should be True
  → Tags not in input format. Check a sample:
    print(dataset[0]["input_text"])  # Should contain "context: <Aka_Gha>"
  → Model hasn't learned tag association. Need more training or curriculum approach.
```

### Import / Dependency Errors
```
"cannot import 'clear_device_cache' from accelerate"
  → Version mismatch. Fix:
    pip install accelerate==0.33.0 peft==0.12.0 transformers==4.44.0

"No module named 'evaluate'"
  → pip install evaluate rouge-score

CUDA version mismatch warnings (cuFFT, cuDNN, cuBLAS)
  → Harmless on Kaggle. These are just registration warnings, not errors.
    They happen because Kaggle pre-loads some CUDA libs. Ignore them.
```

## Quick Diagnostic Commands

### Check GPU memory usage
```python
import torch
print(f"Allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"Reserved:  {torch.cuda.memory_reserved()/1e9:.2f} GB")
print(f"Max:       {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

### Check if model is actually training
```python
# Before training step
param_before = next(model.parameters()).clone()
# After training step
param_after = next(model.parameters())
print("Params changed:", not torch.equal(param_before, param_after))
```

### Check data sanity
```python
sample = tokenized_datasets["train"][0]
print("Input:", tokenizer.decode(sample["input_ids"]))
labels = [l if l != -100 else tokenizer.pad_token_id for l in sample["labels"]]
print("Target:", tokenizer.decode(labels))
```

### Check bf16 support
```python
print("bf16 supported:", torch.cuda.is_bf16_supported())
# If False, use fp32 (no fp16, no bf16):
# fp16=False, bf16=False
```

## Rules
- Always check the SIMPLEST explanation first (fp16, batch size, missing flag)
- If you can't diagnose in 10 minutes, add a debug cell to the notebook that prints intermediate values
- After fixing, do a smoke test (40 steps) before full run
- Log the bug and fix in experiment_tracker.md so you don't hit it again
- Common Kaggle gotcha: if you restart kernel but don't rerun all cells, variables from previous runs can leak and mask bugs

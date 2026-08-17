#!/usr/bin/env python
"""Assemble the English-RAFT training notebook (Kaggle, AfriqueQwen-14B + LoRA).

Run:  python stage2_raft_build/_build_train_nb.py
Emits: notebooks/english_raft/stage2_raft_train_english.ipynb
Cell sources use r'''...''' wrappers so backslash escapes and triple-double-quote
docstrings inside the cells survive verbatim.
"""
import json
from pathlib import Path

CELLS = []
def md(src):   CELLS.append(("markdown", src))
def code(src): CELLS.append(("code", src))

# ------------------------------------------------------------------ CELL 0
md(r'''# English RAFT — AfriqueQwen-14B + LoRA (retrieved exemplars in-prompt)

**The one variable vs AfriqueQwen-14B run-2:** the prompt now carries the top-k dense
BGE-M3 retrieved Q-A exemplars (RAFT). Everything else (LoRA r/alpha/dropout, lr 1e-4,
bf16, completion-only labels, optimizer) is **held at run-2**, so the result reads clean
against run-2's *no-context* English bars.

| Subset | run-2 no-context bar (R1 / RL) | RAFT role |
|---|---|---|
| **Eng_Gha** | **0.4567 / 0.2767** | **PRIMARY ROUGE target** — copy fails here (dense only 0.366); softest RL bar on the board |
| Eng_Eth | 0.5441 / 0.4976 | bonus only (copy/ranker already wins) |
| Eng_Uga | 0.4917 / 0.4051 | bonus only (ranker copy 0.804) |
| Eng_Ken | 0.4615 / 0.3588 | bonus only (ranker copy 0.793) |

**Primary deliverable = rebuild the English TargetLLM (judge) column** from the RAFT answers
(fixes Eng_Eth template echo + Eng_Uga duplicate collapse). One-column-variable submission vs
`submission_stage1b_ranker.csv` -> the judge delta reads directly off the LB.

**Gate:** Eng_Gha val R1 > **0.487** (0.4567 + 0.03 noise margin) -> swap RAFT into Eng_Gha's ROUGE columns.

**Data:** `stage2_raft_build/outputs/{train,val,test}_raft.csv` (upload as a Kaggle dataset).
Exemplars are dense top-3, leave-self-out, twin-dropped, ordered worst->best (most similar LAST).

**Session:** one ~9h RTX Pro 6000 run, no retry. Hard wall-clock guard stops training at T+4.5h
so val + full-test generation always fit.''')

# ------------------------------------------------------------------ CELL 1
code(r'''# ============================================================
# CELL 1: CONFIG
# ============================================================
RAFT_SUBSETS = ['Eng_Eth', 'Eng_Gha', 'Eng_Ken', 'Eng_Uga']   # English only

# ---- Training ----
SMOKE          = False
import os as _os
NUM_WORKERS    = min(8, (_os.cpu_count() or 2))
NUM_EPOCHS     = 2
BATCH_SIZE     = 8            # at MAX_SEQ_LEN=1024 + exemplars; raise if VRAM allows
GRAD_ACCUM     = 1           # eff batch 8 -> ~2258 steps/epoch on 18,062 rows (PF-3)
LEARNING_RATE  = 1e-4
WARMUP_STEPS   = 150
EVAL_STEPS     = 200
EVAL_SUBSET_N  = 2000        # val rows for FAST loss-eval during training
EARLY_STOP_PATIENCE = 3
MAX_SEQ_LEN    = 1024        # RAFT: exemplars+Q+A. NEVER clip the answer; drop exemplars k->2->1.
TRAIN_TIME_BUDGET_H = 4.5    # HARD wall-clock stop so val+test generation fit the session

# ---- LoRA (held at run-2; the only changed variable is the prompt) ----
LORA_R       = 32
LORA_ALPHA   = 64
LORA_DROPOUT = 0.05
USE_RSLORA   = False
LORA_TARGETS = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']

EXP_NAME = 'aq14b_english_raft'

# ---- Dataset slugs ----
PART1_DATASET_SLUG = 'part-2-data';     PART1_FOLDER = 'AfriqueQwen-14B-part1'
PART2_DATASET_SLUG = 'afriquelm-model'; PART2_FOLDER = 'AfriqueQwen-14B-part2'
RAFT_TRAIN_NAME = 'train_raft.csv'
RAFT_VAL_NAME   = 'val_raft.csv'
RAFT_TEST_NAME  = 'test_raft.csv'

print(f'EXP={EXP_NAME} | subsets={RAFT_SUBSETS}')
print(f'LoRA r={LORA_R} a={LORA_ALPHA} | eff_batch={BATCH_SIZE*GRAD_ACCUM} lr={LEARNING_RATE} '
      f'maxlen={MAX_SEQ_LEN} epochs<={NUM_EPOCHS} time_budget={TRAIN_TIME_BUDGET_H}h')''')

# ------------------------------------------------------------------ CELL 2
code(r'''# ============================================================
# CELL 2: SETUP + LOCATE RAFT CSVs
# ============================================================
import os, re, time, unicodedata, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['USE_TF'] = '0'; os.environ['TRANSFORMERS_NO_TF'] = '1'

HF_CACHE = Path('/kaggle/working/hf_cache'); HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(HF_CACHE)
os.environ['TRANSFORMERS_CACHE'] = str(HF_CACHE / 'transformers')

OUTPUT_DIR = Path(f'/kaggle/working/outputs/{EXP_NAME}'); OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_CSV = OUTPUT_DIR / 'training_log.csv'

def find_csv(name):
    hits = sorted(Path('/kaggle/input').glob(f'**/{name}'), key=lambda p: len(p.parts))
    if not hits:
        raise FileNotFoundError(f'Cannot find {name} under /kaggle/input')
    return hits[0]

RAFT_TRAIN = find_csv(RAFT_TRAIN_NAME)
RAFT_VAL   = find_csv(RAFT_VAL_NAME)
RAFT_TEST  = find_csv(RAFT_TEST_NAME)
print('RAFT train:', RAFT_TRAIN)
print('RAFT val  :', RAFT_VAL)
print('RAFT test :', RAFT_TEST)
print('Output    :', OUTPUT_DIR)''')

# ------------------------------------------------------------------ CELL 3
code(r'''# ============================================================
# CELL 3: OFFLINE WHEEL INSTALL  (same as AQ14B run-2)
# ============================================================
import shutil, subprocess, sys, glob

READ_ONLY_WHEELS = '/kaggle/input/notebooks/akarshks/new-wheels-part-2/offline_wheels'
SAFE_WHEELS_DIR  = '/kaggle/working/safe_wheels'
if os.path.exists(SAFE_WHEELS_DIR): shutil.rmtree(SAFE_WHEELS_DIR)
shutil.copytree(READ_ONLY_WHEELS, SAFE_WHEELS_DIR)
for f in os.listdir(SAFE_WHEELS_DIR):
    if f.startswith('numpy') or f.startswith('pandas'):
        os.remove(os.path.join(SAFE_WHEELS_DIR, f))
wheel_files = glob.glob(f'{SAFE_WHEELS_DIR}/*.whl')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q'] + wheel_files, check=True)

import torch, pandas as pd, numpy as np
print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')''')

# ------------------------------------------------------------------ CELL 3b
code(r'''get_ipython().system('pip uninstall -y torchvision tensorflow keras 2>/dev/null; echo done')''')

# ------------------------------------------------------------------ CELL 4
code(r'''# ============================================================
# CELL 4: LOAD RAFT DATA + PROMPT HELPERS
#   Format matches AQ14B: 'question: {q} context: <{subset}>' + newlines + 'answer: {a}'
#   Exemplars ordered worst->best similarity; most-similar LAST (recency bias).
# ============================================================
import pandas as pd, numpy as np

_WS = re.compile(r'\s+')
def clean_text(t):
    if not isinstance(t, str): return ''
    return _WS.sub(' ', unicodedata.normalize('NFC', t)).strip()

def fmt_block(q, a, s):  return f'question: {q} context: <{s}>\n\nanswer: {a}'
def query_stub(q, s):    return f'question: {q} context: <{s}>\n\nanswer:'

def get_exemplars(row):
    # [(q, a), ...] worst->best; ex1 is least similar, exN most similar.
    out = []
    for k in range(1, 4):
        q = clean_text(row.get(f'ex{k}_question', '')); a = clean_text(row.get(f'ex{k}_answer', ''))
        if q and a: out.append((q, a))
    return out

def build_context(exemplars, q, s):
    blocks = [fmt_block(eq, ea, s) for (eq, ea) in exemplars]
    blocks.append(query_stub(q, s))
    return '\n\n'.join(blocks)

def fit_context(row, tok, budget_tokens):
    # Keep the MOST-similar exemplars that fit; drop least-similar (front) first.
    # An exemplar is whole-or-dropped, never clipped. Returns (prompt, prompt_ids, k_used).
    q = clean_text(row['input']); s = row['subset']; exs = get_exemplars(row)
    for keep in range(len(exs), 0, -1):
        sub = exs[len(exs) - keep:]                 # best `keep`, preserve worst->best order
        p = build_context(sub, q, s)
        ids = tok(p, add_special_tokens=True)['input_ids']
        if len(ids) <= budget_tokens:
            return p, ids, keep
    p = query_stub(q, s)                            # query-only fallback
    return p, tok(p, add_special_tokens=True)['input_ids'], 0

raft_train = pd.read_csv(RAFT_TRAIN, dtype=str, keep_default_na=False)
raft_val   = pd.read_csv(RAFT_VAL,   dtype=str, keep_default_na=False)
raft_test  = pd.read_csv(RAFT_TEST,  dtype=str, keep_default_na=False)
raft_train = raft_train[raft_train['subset'].isin(RAFT_SUBSETS)].reset_index(drop=True)
raft_val   = raft_val[raft_val['subset'].isin(RAFT_SUBSETS)].reset_index(drop=True)
raft_test  = raft_test[raft_test['subset'].isin(RAFT_SUBSETS)].reset_index(drop=True)
raft_train = raft_train[raft_train['output'].str.len() > 0].reset_index(drop=True)

print('Rows (English):  train=%d  val=%d  test=%d' % (len(raft_train), len(raft_val), len(raft_test)))
for nm, df in [('train', raft_train), ('val', raft_val), ('test', raft_test)]:
    print(f'  {nm:5s}', df['subset'].value_counts().to_dict())
print('\nExample RAFT prompt (test row 0):\n')
_r0 = raft_test.iloc[0]
print(build_context(get_exemplars(_r0), clean_text(_r0['input']), _r0['subset'])[:900], '...')''')

# ------------------------------------------------------------------ CELL 5
code(r'''# ============================================================
# CELL 5: MERGE MODEL PARTS + LOAD  (symlink 6 shards -> /kaggle/working/full_model)
# ============================================================
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import shutil
set_seed(42)

DEVICE  = 'cuda' if torch.cuda.is_available() else 'cpu'
BF16_OK = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

def find_dir(primary_path, fallback_pattern):
    p = Path(primary_path)
    if p.is_dir(): return p
    hits = [d for d in Path('/kaggle/input').rglob(fallback_pattern) if d.is_dir()]
    if not hits:
        raise FileNotFoundError(f'Cannot find {primary_path} (also tried rglob {fallback_pattern}).')
    return sorted(hits, key=lambda d: len(d.parts))[0]

part1_dir = find_dir(f'/kaggle/input/{PART1_DATASET_SLUG}/{PART1_FOLDER}', PART1_FOLDER)
part2_dir = find_dir(f'/kaggle/input/{PART2_DATASET_SLUG}/{PART2_FOLDER}', PART2_FOLDER)
print(f'Part 1 : {part1_dir}\nPart 2 : {part2_dir}')

MERGED = Path('/kaggle/working/full_model')
if MERGED.exists(): shutil.rmtree(MERGED)
MERGED.mkdir(parents=True)
n = 0
for src_dir in [part1_dir, part2_dir]:
    for src in src_dir.iterdir():
        if src.is_file():
            os.symlink(src.resolve(), MERGED / src.name); n += 1
print(f'Merged {n} files into {MERGED}')
LOCAL_MODEL_PATH = str(MERGED)

tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, use_fast=True, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token; tokenizer.pad_token_id = tokenizer.eos_token_id
print(f'Vocab: {len(tokenizer)} | EOS: {tokenizer.eos_token!r}')

print(f'Loading model in {"bf16" if BF16_OK else "fp32"} ...')
model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH, torch_dtype=torch.bfloat16 if BF16_OK else torch.float32,
    device_map={'': 0}, local_files_only=True)
model.config.use_cache = False
model.gradient_checkpointing_enable()
print(f'Params : {model.num_parameters()/1e9:.2f}B | VRAM {torch.cuda.memory_allocated()/1e9:.1f} GB')''')

# ------------------------------------------------------------------ CELL 6
code(r'''# ============================================================
# CELL 6: TOKENIZE — budget-aware RAFT context + completion-only labels
#   labels = [-100]*len(prompt_ids) + answer_ids(+EOS)   (loss only on the gold answer)
#   Budget: keep the most-similar exemplars that fit MAX_SEQ_LEN; drop least-similar first.
#   The answer + EOS is ALWAYS kept whole (no MAX_SEQ_LEN=512 forced-EOS bug).
# ============================================================
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from datasets import Dataset
EOS_ID = tokenizer.eos_token_id

def build_examples(df, desc):
    ids_list, lbl_list, k_used = [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        ans = clean_text(row['output'])
        answer_ids = tokenizer(' ' + ans, add_special_tokens=False)['input_ids'] + [EOS_ID]
        if len(answer_ids) >= MAX_SEQ_LEN:                 # pathological long answer: keep EOS
            answer_ids = answer_ids[:MAX_SEQ_LEN - 1] + [EOS_ID]
        budget = MAX_SEQ_LEN - len(answer_ids)
        _, pid, keep = fit_context(row, tokenizer, budget)
        ids_list.append(pid + answer_ids)
        lbl_list.append([-100] * len(pid) + answer_ids)
        k_used.append(keep)
    return ids_list, lbl_list, k_used

tr_ids, tr_lbl, tr_k = build_examples(raft_train, 'tokenize train')
_u, _c = np.unique(tr_k, return_counts=True)
print('\nTrain exemplars kept (k):', dict(zip(_u.tolist(), _c.tolist())))
_lens = [len(x) for x in tr_ids]
print('Train seq-len p50/p95/max: %d / %d / %d' %
      (int(np.percentile(_lens, 50)), int(np.percentile(_lens, 95)), max(_lens)))

train_tok = Dataset.from_dict({'input_ids': tr_ids, 'labels': tr_lbl})

class CompletionOnlyCollator:
    def __init__(self, pad): self.pad = pad
    def __call__(self, feats):
        ii = pad_sequence([torch.tensor(f['input_ids']) for f in feats], batch_first=True, padding_value=self.pad)
        am = pad_sequence([torch.ones(len(f['input_ids']), dtype=torch.long) for f in feats], batch_first=True, padding_value=0)
        lb = pad_sequence([torch.tensor(f['labels']) for f in feats], batch_first=True, padding_value=-100)
        return {'input_ids': ii, 'attention_mask': am, 'labels': lb}
collator = CompletionOnlyCollator(tokenizer.pad_token_id)

ev = raft_val.sample(min(EVAL_SUBSET_N, len(raft_val)), random_state=42).reset_index(drop=True)
ev_ids, ev_lbl, _ = build_examples(ev, 'tokenize eval-slice')
eval_tok = Dataset.from_dict({'input_ids': ev_ids, 'labels': ev_lbl})

ex = train_tok[0]; nm = sum(1 for l in ex['labels'] if l == -100)
assert ex['labels'][-1] == EOS_ID, 'answer must end with EOS'
print(f'\nTrain {len(train_tok)} | eval {len(eval_tok)} | sample tokens {len(ex["input_ids"])} | prompt masked {nm}')''')

# ------------------------------------------------------------------ CELL 7
code(r'''# ============================================================
# CELL 7: TRAIN — LoRA + wall-clock guard + early stop on eval_loss
# ============================================================
from transformers import Trainer, TrainingArguments, TrainerCallback, EarlyStoppingCallback
from peft import LoraConfig, get_peft_model, TaskType

class TrainingLogCallback(TrainerCallback):
    def __init__(self, path): self.path = str(path); self.rows = []
    def on_log(self, args, state, control, logs=None, **kw):
        if not logs: return
        self.rows.append({'step': state.global_step, 'epoch': round(state.epoch, 4) if state.epoch else None,
                          'loss': logs.get('loss'), 'eval_loss': logs.get('eval_loss'),
                          'grad_norm': logs.get('grad_norm'), 'learning_rate': logs.get('learning_rate')})
        pd.DataFrame(self.rows).to_csv(self.path, index=False)

class TimeBudgetCallback(TrainerCallback):
    def __init__(self, max_seconds): self.t0 = time.time(); self.max = max_seconds; self.stopped = False
    def on_step_end(self, args, state, control, **kw):
        if not self.stopped and (time.time() - self.t0) > self.max:
            print(f'\n[TIME GUARD] {self.max/3600:.2f}h elapsed -> stop at step {state.global_step}.')
            control.should_training_stop = True; self.stopped = True
        return control

lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=LORA_R, lora_alpha=LORA_ALPHA,
                      lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGETS, bias='none', use_rslora=USE_RSLORA)
model = get_peft_model(model, lora_cfg); model.print_trainable_parameters()
model.enable_input_require_grads(); model.config.use_cache = False

if SMOKE:
    _cfg = dict(max_steps=40, num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                eval_steps=20, save_steps=20, logging_steps=5, warmup_steps=5)
else:
    _cfg = dict(num_train_epochs=NUM_EPOCHS, max_steps=-1, per_device_train_batch_size=BATCH_SIZE,
                gradient_accumulation_steps=GRAD_ACCUM, eval_steps=EVAL_STEPS, save_steps=EVAL_STEPS,
                logging_steps=50, warmup_steps=WARMUP_STEPS)

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR), learning_rate=LEARNING_RATE, weight_decay=0.0,
    fp16=False, bf16=BF16_OK, optim='adamw_torch', gradient_checkpointing=True,
    eval_strategy='steps', save_strategy='steps', per_device_eval_batch_size=8,
    load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
    save_total_limit=2, report_to='none', seed=42, remove_unused_columns=False, save_safetensors=True,
    dataloader_num_workers=NUM_WORKERS, dataloader_persistent_workers=(NUM_WORKERS > 0),
    dataloader_pin_memory=True, **_cfg)

log_cb = TrainingLogCallback(LOG_CSV)
trainer = Trainer(model=model, args=training_args, train_dataset=train_tok, eval_dataset=eval_tok,
                  tokenizer=tokenizer, data_collator=collator,
                  callbacks=[log_cb, TimeBudgetCallback(TRAIN_TIME_BUDGET_H * 3600),
                             EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)])
print(f'eff_batch {_cfg["per_device_train_batch_size"]*_cfg["gradient_accumulation_steps"]} | '
      f'time guard {TRAIN_TIME_BUDGET_H}h | early-stop patience {EARLY_STOP_PATIENCE}')
trainer.train()

adapter_path = OUTPUT_DIR / 'lora_adapter'
model.save_pretrained(str(adapter_path)); tokenizer.save_pretrained(str(adapter_path))
CHECKPOINT_PATH = str(adapter_path)
print(f'\nBest adapter saved -> {adapter_path}')''')

# ------------------------------------------------------------------ CELL 8
code(r'''# ============================================================
# CELL 8: VAL GENERATION (RAFT prompts) + ROUGE + Eng_Gha GATE
# ============================================================
import gc
for _v in ['trainer', 'model', 'log_cb']:
    if _v in globals(): del globals()[_v]
gc.collect()
if torch.cuda.is_available(): torch.cuda.empty_cache()
print(f'VRAM after freeing training model: {torch.cuda.memory_allocated()/1e9:.1f} GB')

from tqdm.auto import tqdm
from itertools import groupby
from peft import PeftModel
from rouge_score import rouge_scorer as rs_module

_adapter = CHECKPOINT_PATH or str(OUTPUT_DIR / 'lora_adapter')
_bm = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH, torch_dtype=torch.bfloat16 if BF16_OK else torch.float32,
    device_map={'': 0}, local_files_only=True)
gen_model = PeftModel.from_pretrained(_bm, _adapter); gen_model.eval(); gen_model.config.use_cache = True
gen_tok = AutoTokenizer.from_pretrained(_adapter, use_fast=True, local_files_only=True)
if gen_tok.pad_token is None: gen_tok.pad_token = gen_tok.eos_token; gen_tok.pad_token_id = gen_tok.eos_token_id

# Per-subset decoding (run-2 English recipe; Qwen over-generates -> length_penalty>1, no_repeat)
_KW = {
 'Eng_Eth': dict(num_beams=4, length_penalty=1.0, no_repeat_ngram_size=3, early_stopping=True,  max_new_tokens=128, min_new_tokens=0),
 'Eng_Gha': dict(num_beams=4, length_penalty=1.2, no_repeat_ngram_size=3, early_stopping=False, max_new_tokens=256, min_new_tokens=80),
 'Eng_Ken': dict(num_beams=4, length_penalty=1.2, no_repeat_ngram_size=3, early_stopping=False, max_new_tokens=256, min_new_tokens=70),
 'Eng_Uga': dict(num_beams=4, length_penalty=1.3, no_repeat_ngram_size=3, early_stopping=False, max_new_tokens=300, min_new_tokens=84),
}
_DEF = _KW['Eng_Gha']

_ECHO = re.compile(r'^\s*this is a question about[^.]*\.\s*(yes\.?\s*)?', re.IGNORECASE)
def postprocess(t):
    t = _ECHO.sub('', t)
    t = re.split(r'\bquestion:', t)[0]          # cut any echoed next exemplar block
    t = re.sub(r'\s+', ' ', t).strip()
    sents, seen = [], []
    for s in re.split(r'(?<=[.!?])\s+', t):
        s = s.strip()
        if s and s not in seen[-3:]: seen.append(s); sents.append(s)
    return ' '.join(sents)

def make_prompts(df):
    prompts = []
    for _, row in df.iterrows():
        kw = _KW.get(row['subset'], _DEF)
        budget = MAX_SEQ_LEN - kw['max_new_tokens']     # reserve generation room
        p, _, _ = fit_context(row, gen_tok, budget)
        prompts.append(p)
    return prompts

@torch.no_grad()
def generate_grouped(prompts, subsets, bs=8):
    preds = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: subsets[i])
    gen_tok.padding_side = 'left'
    for sub, grp in groupby(order, key=lambda i: subsets[i]):
        idxs = list(grp); kw = _KW.get(sub, _DEF)
        for j in tqdm(range(0, len(idxs), bs), desc=f'gen {sub}'):
            ch = idxs[j:j+bs]
            enc = gen_tok([prompts[k] for k in ch], return_tensors='pt', padding=True,
                          truncation=True, max_length=MAX_SEQ_LEN).to(DEVICE)
            out = gen_model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                                     pad_token_id=gen_tok.pad_token_id, eos_token_id=gen_tok.eos_token_id, **kw)
            dec = gen_tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for k, d in zip(ch, dec): preds[k] = postprocess(d)
    gen_tok.padding_side = 'right'
    return preds

val_ids  = raft_val['ID'].tolist()
val_subs = raft_val['subset'].tolist()
val_qs   = [clean_text(x) for x in raft_val['input'].tolist()]
val_refs = [clean_text(x) for x in raft_val['output'].tolist()]
val_preds = generate_grouped(make_prompts(raft_val), val_subs)

_sc = rs_module.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
def _r(p, r): s = _sc.score(r, p); return s['rouge1'].fmeasure, s['rouge2'].fmeasure, s['rougeL'].fmeasure
R = np.array([_r(p, r) for p, r in zip(val_preds, val_refs)])

pd.DataFrame({'id': val_ids, 'subset': val_subs, 'question': val_qs, 'reference': val_refs,
              'prediction': val_preds, 'ref_words': [len(r.split()) for r in val_refs],
              'gen_words': [len(p.split()) for p in val_preds],
              'rouge1': R[:, 0], 'rouge2': R[:, 1], 'rougeL': R[:, 2]}
             ).to_csv(OUTPUT_DIR / 'val_predictions_raft.csv', index=False)

BARS = {'Eng_Eth': (0.5441, 0.4976), 'Eng_Gha': (0.4567, 0.2767),
        'Eng_Ken': (0.4615, 0.3588), 'Eng_Uga': (0.4917, 0.4051)}
print(f'\n{"Subset":10s} {"R1":>7s} {"RL":>7s} | {"barR1":>7s} {"barRL":>7s} {"dR1":>7s} {"gate":>6s} {"n":>5s} {"g/r":>5s}')
print('-' * 72); rows = []
for sub in RAFT_SUBSETS:
    idx = [i for i, s in enumerate(val_subs) if s == sub]
    if not idx: continue
    r1 = R[idx, 0].mean(); rl = R[idx, 2].mean(); b1, bl = BARS[sub]
    ratio = np.mean([len(val_preds[i].split()) for i in idx]) / max(np.mean([len(val_refs[i].split()) for i in idx]), 1)
    gate = 'SWAP' if r1 > b1 + 0.03 else '-'
    print(f'{sub:10s} {r1:7.4f} {rl:7.4f} | {b1:7.4f} {bl:7.4f} {r1-b1:+7.4f} {gate:>6s} {len(idx):5d} {ratio:5.2f}')
    rows.append({'subset': sub, 'rouge1': r1, 'rougeL': rl, 'bar_r1': b1, 'bar_rl': bl,
                 'delta_r1': r1 - b1, 'swap': gate == 'SWAP', 'n': len(idx), 'gen_ref_ratio': ratio})
pd.DataFrame(rows).to_csv(OUTPUT_DIR / 'val_results_raft.csv', index=False)
print('-' * 72)
print('GATE: Eng_Gha R1 > 0.487 (0.4567+0.03) -> swap RAFT into Eng_Gha TargetR1F1/RLF1.')
print('PRIMARY: regardless of ROUGE, RAFT answers feed the English TargetLLM (judge) rebuild.')''')

# ------------------------------------------------------------------ CELL 8b
code(r'''# ============================================================
# CELL 8b: TEST GENERATION -> test_predictions_raft.csv (4 English subsets, 1462 rows)
#   Feeds the local merge: TargetLLM rebuild (primary) + Eng_Gha ROUGE swap (if gated).
# ============================================================
test_ids  = raft_test['ID'].tolist()
test_subs = raft_test['subset'].tolist()
test_qs   = [clean_text(x) for x in raft_test['input'].tolist()]
test_preds = generate_grouped(make_prompts(raft_test), test_subs)

out = pd.DataFrame({'ID': test_ids, 'subset': test_subs, 'question': test_qs, 'prediction': test_preds})
out.to_csv(OUTPUT_DIR / 'test_predictions_raft.csv', index=False)
print(f'Saved {len(out)} RAFT test preds -> {OUTPUT_DIR}/test_predictions_raft.csv')
for sub in RAFT_SUBSETS:
    idx = [i for i, s in enumerate(test_subs) if s == sub]
    if idx:
        print(f'  {sub:10s} n={len(idx):4d} avg_gen_words={np.mean([len(test_preds[i].split()) for i in idx]):.1f}')''')

# ------------------------------------------------------------------ CELL 9 DIAG
code(r'''# ============================================================
# CELL 9: DIAG — loss curve
# ============================================================
import matplotlib.pyplot as plt
if LOG_CSV.exists():
    ldf = pd.read_csv(LOG_CSV); lo = ldf.dropna(subset=['loss'])
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(lo['step'], lo['loss'], lw=1.4, color='steelblue', label='train loss')
    if 'eval_loss' in ldf.columns and ldf['eval_loss'].notna().any():
        ev = ldf.dropna(subset=['eval_loss'])
        ax.plot(ev['step'], ev['eval_loss'], lw=1.8, color='seagreen', marker='o', ms=4, label='eval loss')
    ax.set_xlabel('step'); ax.set_ylabel('loss'); ax.set_title('English RAFT — loss'); ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / 'diag_loss.png', dpi=140, bbox_inches='tight'); plt.show()
    print(f'final train loss {lo["loss"].iloc[-1]:.4f} | min eval {ldf["eval_loss"].min():.4f}')
else:
    print('no training log yet')''')

# ------------------------------------------------------------------ CELL 10 markdown
md(r'''## After the run — local merge (CPU, no GPU)

Outputs to bring back: `val_results_raft.csv`, `val_predictions_raft.csv`, `test_predictions_raft.csv`,
`training_log.csv`, the `lora_adapter/`, and `diag_loss.png`.

**Decision (read `val_results_raft.csv`):**

1. **PRIMARY — TargetLLM (judge) rebuild.** Build a submission byte-identical to
   `submission_stage1b_ranker.csv` except the **English TargetLLM** cells, replaced by
   `test_predictions_raft.csv`. ROUGE columns unchanged -> R1F1/RLF1 must come back identical, so the
   **judge delta reads straight off the LB.** Success = LB Judge > 0.6941 AND overall > 0.5831.

2. **SECONDARY — Eng_Gha ROUGE swap.** Only if `swap == True` for Eng_Gha (val R1 > 0.487): also write the
   Eng_Gha RAFT answers into TargetR1F1/TargetRLF1. Don't expect Eng_Eth/Uga/Ken to gate — their copy bars
   (0.63–0.80) are above generation's reach; treat any SWAP there as a re-plan-the-endgame surprise.

3. **FAILURE — nothing gates and judge <= 0.6941.** Revert; `submission_stage1b_ranker.csv` stays live.
   Autopsy: read 20 gens/subset in `val_predictions_raft.csv` — echoing the template? ignoring exemplars
   (verbatim-copying ex3)? wrong length? Nothing lost but the session.

Same one-variable audit as always: 2618 rows, exact ID order, 0 empties, 0 unintended diffs.''')

# ------------------------------------------------------------------ assemble
def cell(t, s):
    if t == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": s}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

nb = {
    "cells": [cell(t, s) for (t, s) in CELLS],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path(__file__).resolve().parent.parent / "notebooks" / "english_raft" / "stage2_raft_train_english.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}  ({len(CELLS)} cells)")

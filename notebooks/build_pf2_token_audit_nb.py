#!/usr/bin/env python
"""
Builder for `stage2_pf2_token_audit.ipynb` — PF-2 of the Stage-2 RAFT plan.

CPU-only Kaggle notebook (tokenizer only, NO GPU, no model weights loaded). Replicates the
EXACT run-2 training tokenization (afriqwen-14b_lora_2.ipynb Cell 7) on the RAFT prompts built by
stage2_raft_build (train/val/test_raft.csv with dense BGE-M3 exemplars) and reports the real token
budget per English subset so MAX_SEQ_LEN is chosen BEFORE the 9-hour GPU session.

Run: python notebooks/build_pf2_token_audit_nb.py  ->  writes notebooks/stage2_pf2_token_audit.ipynb

Kaggle attachments required:
  - the AfriqueQwen-14B model dataset (part1 + part2) — for the tokenizer files only
  - the RAFT dataset = upload stage2_raft_build/outputs/{train,val,test}_raft.csv
  - (optional) the offline wheels dataset — only used if transformers can't load the tokenizer
"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})


def code(text):
    CELLS.append({
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": text.rstrip("\n").splitlines(keepends=True),
    })


md("""# Stage-2 PF-2 — RAFT token-budget audit (CPU only)

Picks `MAX_SEQ_LEN` for the RAFT fine-tune **before** spending the one no-retry 9-hour GPU session.

What it does:
1. Loads ONLY the AfriqueQwen-14B (Qwen3) tokenizer — no model weights, no GPU.
2. Rebuilds each RAFT row exactly as run-2 training tokenizes it (Cell 7):
   `prompt_ids = tok(raft_prompt, add_special_tokens=True)` (exemplars + question, ends at `answer:`),
   `answer_ids = tok(' '+answer, add_special_tokens=False) + [EOS]`, `total = len(prompt)+len(answer)`.
3. Reports per-subset token distributions and, for candidate `MAX_SEQ_LEN` values, the **% of train
   rows whose answer/EOS would be clipped** (the forced-EOS truncation bug we must not repeat).
4. Reports what dropping k=3→2→1 exemplars does to the budget (the drop-before-clip rule).

**Rule (from the 06-08 Luganda lesson): drop exemplars before ever clipping an answer/EOS.**
""")

code(r"""# ============================================================
# CELL 1: CONFIG
# ============================================================
ENGLISH = ['Eng_Eth', 'Eng_Gha', 'Eng_Ken', 'Eng_Uga']
K_TARGET = 3

# MAX_SEQ_LEN candidates to evaluate (run-2 used 512 with NO exemplars; RAFT adds 3 Q-A blocks)
SEQ_CANDIDATES = [512, 640, 768, 896, 1024, 1152, 1280, 1536]

# Model dataset slugs (same as afriqwen-14b_lora_2.ipynb) — tokenizer lives in these
PART1_DATASET_SLUG = 'part-2-data';     PART1_FOLDER = 'AfriqueQwen-14B-part1'
PART2_DATASET_SLUG = 'afriquelm-model'; PART2_FOLDER = 'AfriqueQwen-14B-part2'

# Offline wheels (only used as a fallback if the tokenizer can't load from Kaggle's base env)
READ_ONLY_WHEELS = '/kaggle/input/notebooks/akarshks/new-wheels-part-2/offline_wheels'

import os, json
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['USE_TF'] = '0'; os.environ['TRANSFORMERS_NO_TF'] = '1'
OUT = Path('/kaggle/working'); OUT.mkdir(parents=True, exist_ok=True)
print('English subsets:', ENGLISH, '| K=', K_TARGET)
print('MAX_SEQ_LEN candidates:', SEQ_CANDIDATES)""")

code(r"""# ============================================================
# CELL 2: RESOLVE MODEL DIR + LOAD TOKENIZER ONLY (no weights, no GPU)
# Symlink the model parts into one dir (0 bytes) so AutoTokenizer finds tokenizer.json etc.
# ============================================================
import shutil, glob, sys, subprocess

def _try_import_tokenizer():
    from transformers import AutoTokenizer  # noqa
    return AutoTokenizer

try:
    AutoTokenizer = _try_import_tokenizer()
except Exception as e:
    print('transformers import failed -> installing offline wheels:', str(e)[:120])
    safe = '/kaggle/working/safe_wheels'
    if os.path.exists(safe): shutil.rmtree(safe)
    shutil.copytree(READ_ONLY_WHEELS, safe)
    whls = glob.glob(f'{safe}/*.whl')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q'] + whls, check=True)
    AutoTokenizer = _try_import_tokenizer()

def find_dir(primary_path, fallback_pattern):
    p = Path(primary_path)
    if p.is_dir(): return p
    hits = [d for d in Path('/kaggle/input').rglob(fallback_pattern) if d.is_dir()]
    if not hits:
        raise FileNotFoundError(f'Cannot find {primary_path} (rglob {fallback_pattern}).\n'
                                f'/kaggle/input: {sorted(str(d) for d in Path("/kaggle/input").iterdir())}')
    return sorted(hits, key=lambda d: len(d.parts))[0]

part1 = find_dir(f'/kaggle/input/{PART1_DATASET_SLUG}/{PART1_FOLDER}', PART1_FOLDER)
part2 = find_dir(f'/kaggle/input/{PART2_DATASET_SLUG}/{PART2_FOLDER}', PART2_FOLDER)
MERGED = Path('/kaggle/working/full_model')
if MERGED.exists(): shutil.rmtree(MERGED)
MERGED.mkdir(parents=True)
for src_dir in [part1, part2]:
    for src in src_dir.iterdir():
        if src.is_file() and not (MERGED / src.name).exists():
            os.symlink(src.resolve(), MERGED / src.name)

tokenizer = AutoTokenizer.from_pretrained(str(MERGED), use_fast=True, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token; tokenizer.pad_token_id = tokenizer.eos_token_id
EOS_ID = tokenizer.eos_token_id
print(f'Tokenizer OK | vocab={len(tokenizer)} | EOS={tokenizer.eos_token!r} ({EOS_ID})')""")

code(r"""# ============================================================
# CELL 3: LOAD RAFT DATASETS (train/val/test_raft.csv)
# ============================================================
import pandas as pd

def find_csv(name):
    hits = sorted(Path('/kaggle/input').glob(f'**/{name}'), key=lambda p: len(p.parts))
    if not hits:
        raise FileNotFoundError(f'Cannot find {name} under /kaggle/input — upload stage2_raft_build/outputs as a dataset')
    return hits[0]

raft = {}
for split in ['train', 'val', 'test']:
    df = pd.read_csv(find_csv(f'{split}_raft.csv'), dtype=str, keep_default_na=False)
    raft[split] = df
    print(f'{split}_raft.csv: {len(df)} rows | cols={[c for c in df.columns if c.startswith("ex1") or c in ("ID","subset","input","output","n_exemplars")][:8]}')
print('subset counts (train):'); print(raft['train']['subset'].value_counts().to_string())""")

code(r"""# ============================================================
# CELL 4: REPLICATE run-2 TOKENIZATION EXACTLY + measure tokens at k=3/2/1
# prompt format (AQ14B run-2):  'question: {q} context: <{s}>\n\nanswer:'  (+ ' {a}' for an exemplar)
# training: prompt_ids = tok(prompt, add_special_tokens=True);
#           answer_ids = tok(' '+answer, add_special_tokens=False) + [EOS]
# ============================================================
import numpy as np

def make_prompt(q, s):   return f'question: {q} context: <{s}>\n\nanswer:'
def fmt_block(q, a, s):  return f'question: {q} context: <{s}>\n\nanswer: {a}'

def exemplars_in_order(row):
    # Stored worst->best (ex1=worst ... exK=best, most-similar LAST). Skip empty trailing slots.
    exs = []
    for k in range(1, K_TARGET + 1):
        q = row.get(f'ex{k}_question', ''); a = row.get(f'ex{k}_answer', '')
        if isinstance(q, str) and q.strip():
            exs.append((q, a))
    return exs

def raft_prompt_text(row, k_use):
    # Prompt (no answer) using the LAST k_use exemplars (keep the most-similar ones).
    exs = exemplars_in_order(row)
    if k_use < len(exs):
        exs = exs[len(exs) - k_use:]   # keep best k_use (they are last)
    s = row['subset']
    blocks = [fmt_block(q, a, s) for (q, a) in exs]
    blocks.append(make_prompt(row['input'], s))
    return '\n\n'.join(blocks)

def tok_len(text, specials):
    return len(tokenizer(text, add_special_tokens=specials, truncation=False)['input_ids'])

def measure(df, split):
    recs = []
    for _, row in df.iterrows():
        n_ex = len(exemplars_in_order(row))
        ans = row.get('output', '') or ''
        alen = (tok_len(' ' + ans, False) + 1) if ans.strip() else 0   # +EOS; test has no answer
        rec = {'subset': row['subset'], 'n_ex': n_ex, 'ans_tok': alen}
        for k in [3, 2, 1]:
            plen = tok_len(raft_prompt_text(row, k), True)
            rec[f'prompt_k{k}'] = plen
            rec[f'total_k{k}'] = plen + alen
        recs.append(rec)
    out = pd.DataFrame(recs); out['split'] = split
    return out

meas = pd.concat([measure(raft[s], s) for s in ['train', 'val', 'test']], ignore_index=True)
print('measured rows:', len(meas))
print('tok/word sanity (train, prompt_k3 vs words):',
      round((meas[meas.split=='train'].prompt_k3.sum()) /
            max(1, raft['train']['input'].str.split().map(len).sum() +
                   sum(raft['train'][f'ex{k}_question'].str.split().map(len).sum() +
                       raft['train'][f'ex{k}_answer'].str.split().map(len).sum() for k in [1,2,3])), 3))""")

code(r"""# ============================================================
# CELL 5: PER-SUBSET DISTRIBUTIONS + TRUNCATION % AT EACH MAX_SEQ_LEN  (train split = binding)
# ============================================================
def pctl(s, p): return int(np.percentile(s, p)) if len(s) else 0

tr = meas[meas.split == 'train']
print('=== TRAIN total-sequence tokens at k=3 (prompt+answer+EOS) ===')
print(f'{"subset":10s} {"n":>5s} {"med":>5s} {"p90":>5s} {"p95":>5s} {"p99":>5s} {"max":>6s}  {"ans_med":>7s}')
for sub in ENGLISH + ['ALL']:
    g = tr if sub == 'ALL' else tr[tr.subset == sub]
    t = g['total_k3']
    print(f'{sub:10s} {len(g):5d} {pctl(t,50):5d} {pctl(t,90):5d} {pctl(t,95):5d} {pctl(t,99):5d} {int(t.max()):6d}  {pctl(g["ans_tok"],50):7d}')

print('\n=== % of TRAIN rows over budget at k=3 (answer/EOS would be CLIPPED) ===')
hdr = ' '.join(f'{L:>6d}' for L in SEQ_CANDIDATES)
print(f'{"subset":10s} {hdr}')
for sub in ENGLISH + ['ALL']:
    g = tr if sub == 'ALL' else tr[tr.subset == sub]
    t = g['total_k3']
    row = ' '.join(f'{100*(t>L).mean():6.1f}' for L in SEQ_CANDIDATES)
    print(f'{sub:10s} {row}')

print('\n=== if we DROP to k=2 / k=1, ALL-subset over-budget %  ===')
for klabel, col in [('k=3','total_k3'), ('k=2','total_k2'), ('k=1','total_k1')]:
    t = tr[col]
    row = ' '.join(f'{100*(t>L).mean():6.1f}' for L in SEQ_CANDIDATES)
    print(f'{klabel:5s} {row}')""")

code(r"""# ============================================================
# CELL 6: PICK MAX_SEQ_LEN + drop-rule effect + WRITE pf2_token_audit.json
# Decision: smallest candidate where k=3 ALL-subset max is covered (no clip);
# else smallest where the drop-to-k2/k1 rule clears every row.
# ============================================================
def over(col, L): return int((tr[col] > L).sum())

chosen = None
for L in SEQ_CANDIDATES:
    if over('total_k3', L) == 0:
        chosen, mode = L, 'k=3 fits all rows, no exemplar drop needed'; break
if chosen is None:
    for L in SEQ_CANDIDATES:
        # rows over at k3 must fit at k2, and rows over at k2 must fit at k1
        if over('total_k1', L) == 0:
            n3, n2 = over('total_k3', L), over('total_k2', L)
            chosen, mode = L, f'drop-rule: {n3} rows ->k2, {n2} rows ->k1 (then all fit)'; break
if chosen is None:
    chosen, mode = SEQ_CANDIDATES[-1], 'WARNING: even k=1 overflows largest candidate — raise SEQ_CANDIDATES'

summary = {
    'tokenizer_vocab': len(tokenizer), 'eos_id': EOS_ID, 'K_TARGET': K_TARGET,
    'chosen_max_seq_len': chosen, 'decision': mode,
    'per_subset_train_k3': {}, 'drop_rule_counts_at_chosen': {
        'over_k3': over('total_k3', chosen), 'over_k2': over('total_k2', chosen), 'over_k1': over('total_k1', chosen)},
}
for sub in ENGLISH:
    g = tr[tr.subset == sub]
    summary['per_subset_train_k3'][sub] = {
        'n': int(len(g)), 'med': pctl(g.total_k3,50), 'p95': pctl(g.total_k3,95),
        'p99': pctl(g.total_k3,99), 'max': int(g.total_k3.max()),
        'ans_med': pctl(g.ans_tok,50), 'mean_n_ex': round(float(g.n_ex.mean()), 3)}

(OUT / 'pf2_token_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
meas.to_csv(OUT / 'pf2_token_lengths.csv', index=False)
print(json.dumps(summary, indent=2))
print(f'\n==> CHOSEN MAX_SEQ_LEN = {chosen}  ({mode})')
print('Wrote /kaggle/working/pf2_token_audit.json + pf2_token_lengths.csv')""")

NB = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent / "stage2_pf2_token_audit.ipynb"
out_path.write_text(json.dumps(NB, indent=1), encoding="utf-8")
print(f"Wrote {out_path} ({len(CELLS)} cells)")

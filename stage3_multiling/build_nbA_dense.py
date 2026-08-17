#!/usr/bin/env python
"""
Builder for NB-A = `nbA_multiling_dense_retrieval.ipynb` (Kaggle GPU).

Ports the LB-proven Stage-1 dense engine (BGE-M3, within-subset, brute-force cosine) to:
  - ALL 7 ROUGE subsets (Eng_Eth/Gha/Ken/Uga + Aka_Gha/Lug_Uga/Swa_Ken), and
  - retrieval corpus = Train UNION Val (not train-only), leave-self-out by ID for train/val queries.

Outputs (to /kaggle/working, bring back as a dataset for NB-C):
  neighbors_{train,val,test}.csv   top-10 dense neighbors/query with dense_sim + char_sim
  nbA_val_results.csv              per-subset dense-vs-char top-1 copy R1/RL + oracle@3
  nbA_decision.json                per-subset adoption (dense replaces char iff +>=0.005, no drop>0.01)

Run: python stage3_multiling/build_nbA_dense.py  ->  writes the .ipynb next to this file.
"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s})

md("""# NB-A — Multilingual dense retrieval (BGE-M3), corpus = Train UNION Val, all 7 ROUGE subsets

Biggest lever for 2026-06-14: **non-English (Aka/Lug/Swa = 41.8% of test rows) is still on char copy.**
This ports the LB-proven dense recipe there, and re-does English with the **train UNION val** corpus
(more near-twins -> higher copy ROUGE). English already uses dense+ranker; this only grows its corpus.

**Attach (1 Kaggle dataset, internet ON, GPU ON):** `Train.csv, Val.csv, Test.csv` (from
`stage0_retrieval/data/`). BGE-M3 downloads from HF on first run (or attach an offline BGE-M3 dataset).

**Bring back:** `neighbors_{train,val,test}.csv`, `nbA_val_results.csv`, `nbA_decision.json`.
""")

code("""# Cell 1 - setup
import warnings, subprocess, sys
warnings.filterwarnings('ignore')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rouge-score'], check=True)

import os, json, time, glob, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

# all 7 ROUGE-scorable subsets (Amh_Eth is judge-only -> excluded; handled elsewhere)
SUBSETS = ['Eng_Eth', 'Eng_Gha', 'Eng_Ken', 'Eng_Uga', 'Aka_Gha', 'Lug_Uga', 'Swa_Ken']
DENSE_MODEL = 'BAAI/bge-m3'
TOPK = 10
ADOPT_MIN_GAIN = 0.005
ADOPT_MAX_DROP = 0.01
OUT = '/kaggle/working'
SCORER = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def find(f):
    h = sorted(glob.glob(f'/kaggle/input/**/{f}', recursive=True), key=len)
    assert h, f'{f} not found under /kaggle/input'
    return h[0]
def score_pair(ref, hyp):
    if not ref or not hyp: return 0.0, 0.0
    s = SCORER.score(ref, hyp)
    return s['rouge1'].fmeasure, s['rougeL'].fmeasure""")

code("""# Cell 2 - load data + the BGE-M3 model (GPU)
import torch
from sentence_transformers import SentenceTransformer
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
log(f'device={DEV}')
model = SentenceTransformer(DENSE_MODEL, device=DEV)
model.max_seq_length = 512

train = pd.read_csv(find('Train.csv'))
val   = pd.read_csv(find('Val.csv'))
test  = pd.read_csv(find('Test.csv'))
for d in (train, val, test):
    d['input'] = d['input'].astype(str)
for d in (train, val):
    d['output'] = d['output'].astype(str)
log(f'train {len(train)} | val {len(val)} | test {len(test)}')

def encode(texts):
    return model.encode(texts, batch_size=64 if DEV == 'cuda' else 16,
                        normalize_embeddings=True, show_progress_bar=False).astype(np.float32)""")

code("""# Cell 3 - per-subset retrieval, corpus = train UNION val, leave-self-out by position
# For each subset: corpus = [train_sub ; val_sub]; queries(train)=corpus[:n_tr],
# queries(val)=corpus[n_tr:], queries(test)=encoded separately. Dump top-K with dense+char sims.
neigh_rows = []
val_eval = {}

for sub in SUBSETS:
    tr = train[train.subset == sub].reset_index(drop=True)
    va = val[val.subset == sub].reset_index(drop=True)
    te = test[test.subset == sub].reset_index(drop=True)
    n_tr, n_va = len(tr), len(va)

    corpus_ids  = pd.concat([tr['ID'], va['ID']], ignore_index=True).tolist()
    corpus_q    = pd.concat([tr['input'], va['input']], ignore_index=True).tolist()
    corpus_ans  = pd.concat([tr['output'], va['output']], ignore_index=True).tolist()

    t0 = time.time()
    C = encode(corpus_q)                      # (n_corpus, d)  train+val question embeddings
    T = encode(te['input'].tolist()) if len(te) else np.zeros((0, C.shape[1]), np.float32)
    log(f'{sub}: corpus {len(corpus_ids)} (tr {n_tr}+va {n_va}), test {len(te)} encoded in {time.time()-t0:.0f}s')

    # char TF-IDF over the SAME corpus (for ranker features + quality floor)
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2)
    Xc = cv.fit_transform(corpus_q)

    def dump(split, q_emb, q_texts, q_ids, self_offset):
        # self_offset: corpus column index of query i (or None for test = no self-exclusion)
        D = (q_emb @ C.T).astype(np.float32)              # dense sims (n_q, n_corpus)
        Hc = cosine_similarity(cv.transform(q_texts), Xc).astype(np.float32)  # char sims
        if self_offset is not None:
            for i in range(len(q_ids)):
                D[i, self_offset + i] = -np.inf           # leave-self-out
        top = np.argsort(-D, axis=1)[:, :TOPK]
        for i in range(len(q_ids)):
            for rank, d in enumerate(top[i]):
                neigh_rows.append({'split': split, 'subset': sub, 'query_ID': q_ids[i],
                                   'rank': rank, 'neighbor_ID': corpus_ids[d],
                                   'score': float(D[i, d]), 'dense_sim': float(D[i, d]),
                                   'char_sim': float(Hc[i, d])})
        return D, top

    Dtr, _ = dump('train', C[:n_tr], tr['input'].tolist(), tr['ID'].tolist(), 0)
    Dva, top_va = dump('val', C[n_tr:], va['input'].tolist(), va['ID'].tolist(), n_tr)
    if len(te):
        dump('test', T, te['input'].tolist(), te['ID'].tolist(), None)

    # val eval: dense top-1 vs char top-1 vs oracle@3 (leave-self-out already applied to Dva)
    refs = va['output'].tolist()
    Hva = cosine_similarity(cv.transform(va['input'].tolist()), Xc).astype(np.float32)
    for i in range(n_va):
        Hva[i, n_tr + i] = -np.inf
    char_top1 = np.argmax(Hva, axis=1)
    r1d = r1c = rld = rlc = o3 = 0.0
    for i in range(n_va):
        a_d = corpus_ans[top_va[i, 0]]; a_c = corpus_ans[char_top1[i]]
        p = score_pair(refs[i], a_d); r1d += p[0]; rld += p[1]
        pc = score_pair(refs[i], a_c); r1c += pc[0]; rlc += pc[1]
        o3 += max(score_pair(refs[i], corpus_ans[top_va[i, k]])[0] for k in range(3))
    val_eval[sub] = {'n': n_va, 'dense_R1': r1d/n_va, 'dense_RL': rld/n_va,
                     'char_R1': r1c/n_va, 'char_RL': rlc/n_va, 'oracle3_R1': o3/n_va}
    del C, T, Dtr, Dva, Xc
log('all subsets done')""")

code("""# Cell 4 - tables + per-subset adoption decision (dense vs char, train UNION val corpus)
ev = pd.DataFrame(val_eval).T
ev.index.name = 'subset'
print('=== NB-A val top-1 copy (corpus = train UNION val) ===')
print(ev[['n','char_R1','dense_R1','char_RL','dense_RL','oracle3_R1']].round(4).to_string())

w = ev['n'].values
def wavg(col): return float(np.average(ev[col], weights=w))
print(f"\\nweighted  char_R1 {wavg('char_R1'):.4f} -> dense_R1 {wavg('dense_R1'):.4f}  "
      f"(+{wavg('dense_R1')-wavg('char_R1'):.4f})")
print(f"weighted  char_RL {wavg('char_RL'):.4f} -> dense_RL {wavg('dense_RL'):.4f}  "
      f"(+{wavg('dense_RL')-wavg('char_RL'):.4f})   oracle@3 {wavg('oracle3_R1'):.4f}")

decision = {'corpus': 'train_union_val', 'adopt_min_gain': ADOPT_MIN_GAIN,
            'adopt_max_drop': ADOPT_MAX_DROP, 'per_subset': {}}
for sub in SUBSETS:
    e = val_eval[sub]
    gain = e['dense_R1'] - e['char_R1']
    adopt = gain >= ADOPT_MIN_GAIN              # per-subset (no cross-subset drop: each is independent here)
    decision['per_subset'][sub] = {'dense_R1': round(e['dense_R1'],4), 'char_R1': round(e['char_R1'],4),
                                   'gain': round(gain,4), 'adopt_dense': bool(adopt),
                                   'oracle3_R1': round(e['oracle3_R1'],4)}
    log(f"{sub}: dense {'ADOPTED' if adopt else 'rejected'} (gain {gain:+.4f})")""")

code("""# Cell 5 - write neighbors + results + decision
nb = pd.DataFrame(neigh_rows)
for split in ['train', 'val', 'test']:
    nb[nb.split == split].to_csv(f'{OUT}/neighbors_{split}.csv', index=False)
    log(f"neighbors_{split}.csv: {(nb.split==split).sum()} rows")
ev.reset_index().to_csv(f'{OUT}/nbA_val_results.csv', index=False)
with open(f'{OUT}/nbA_decision.json', 'w') as f:
    json.dump(decision, f, indent=2)
print('\\nWrote neighbors_{train,val,test}.csv + nbA_val_results.csv + nbA_decision.json')
print('Next: feed these to NB-C (select_and_build). For Aka/Lug also run NB-B (translation pivot) and let NB-C pick the winner.')""")

nbk = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
       "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python"}}}
out = Path(__file__).resolve().parent / "nbA_multiling_dense_retrieval.ipynb"
out.write_text(json.dumps(nbk, indent=1), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells)")

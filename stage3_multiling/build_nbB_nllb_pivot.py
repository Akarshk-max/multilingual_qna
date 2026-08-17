#!/usr/bin/env python
"""
Builder for NB-B = `nbB_nllb_translate_pivot.ipynb` (Kaggle GPU).

Translation-pivot retrieval for the two weakest, poorest-BGE-coverage subsets (Aka_Gha, Lug_Uga):
  1. NLLB-200-3.3B translates every question (train UNION val UNION test) native -> English.
  2. BGE-M3 embeds the TRANSLATED English questions (BGE is strongest in English space).
  3. Retrieve nearest neighbor within-subset by translated-English cosine; corpus = train UNION val,
     leave-self-out by ID.
  4. NB-C copies the neighbor's ORIGINAL NATIVE answer (ROUGE needs native tokens) — translation only
     improves the MATCH, never the answer.

A/B vs NB-A native dense happens in NB-C (per subset, val-gated). NB-B just reports pivot top-1 copy R1/RL
and dumps neighbors_pivot_{train,val,test}.csv.

Run: python stage3_multiling/build_nbB_nllb_pivot.py  ->  writes the .ipynb next to this file.
"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s})

md("""# NB-B — NLLB-3.3B translation-pivot retrieval (Aka_Gha + Lug_Uga)

For Akan (char copy only 0.384, no model covers it) and Luganda, BGE-M3's native embeddings may be weak.
Translate q -> English, match in BGE's strong English space, then **copy the native answer**.

**Attach (internet ON, GPU ON):** `Train.csv, Val.csv, Test.csv` + the **NLLB-200-3.3B** model
(offline dataset, or it downloads `facebook/nllb-200-3.3B` from HF). BGE-M3 from HF.

**Bring back:** `neighbors_pivot_{train,val,test}.csv`, `nbB_val_results.csv`.

Run CONCURRENTLY with NB-A (2-GPU Kaggle concurrency) so both finish in one ~3h wall-clock block.
""")

code("""# Cell 1 - setup
import warnings, subprocess, sys
warnings.filterwarnings('ignore')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rouge-score'], check=True)

import os, json, time, glob
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

PIVOT_SUBSETS = ['Aka_Gha', 'Lug_Uga']
SRC_LANG = {'Aka_Gha': 'aka_Latn', 'Lug_Uga': 'lug_Latn'}
TGT_LANG = 'eng_Latn'
NLLB_HF  = 'facebook/nllb-200-3.3B'   # used if no offline dataset is attached
DENSE_MODEL = 'BAAI/bge-m3'
TOPK = 10
OUT = '/kaggle/working'
SCORER = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def find(f):
    h = sorted(glob.glob(f'/kaggle/input/**/{f}', recursive=True), key=len)
    assert h, f'{f} not found under /kaggle/input'
    return h[0]
def find_nllb():
    # an offline NLLB dataset has a config.json next to a tokenizer; else fall back to HF id
    for cfg in glob.glob('/kaggle/input/**/config.json', recursive=True):
        d = os.path.dirname(cfg)
        if any('nllb' in p.lower() for p in d.split(os.sep)) and glob.glob(d + '/*.safetensors'):
            return d
    log('no offline NLLB dataset found -> downloading from HF (internet ON required)')
    return NLLB_HF
def score_pair(ref, hyp):
    if not ref or not hyp: return 0.0, 0.0
    s = SCORER.score(ref, hyp)
    return s['rouge1'].fmeasure, s['rougeL'].fmeasure""")

code("""# Cell 2 - load data + models (NLLB translator + BGE-M3 embedder)
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

train = pd.read_csv(find('Train.csv')); val = pd.read_csv(find('Val.csv')); test = pd.read_csv(find('Test.csv'))
for d in (train, val, test): d['input'] = d['input'].astype(str)
for d in (train, val): d['output'] = d['output'].astype(str)

NLLB_PATH = find_nllb()
log(f'loading NLLB from {NLLB_PATH}')
nllb_tok = AutoTokenizer.from_pretrained(NLLB_PATH)
nllb = AutoModelForSeq2SeqLM.from_pretrained(
    NLLB_PATH, torch_dtype=torch.bfloat16 if BF16 else torch.float32,
    device_map={'': 0} if DEV == 'cuda' else None)
nllb.eval()

def tgt_id():
    try:    return nllb_tok.convert_tokens_to_ids(TGT_LANG)
    except Exception: return nllb_tok.lang_code_to_id[TGT_LANG]

@torch.no_grad()
def translate(texts, src, batch=32):
    nllb_tok.src_lang = src
    out = []
    fb = tgt_id()
    for i in range(0, len(texts), batch):
        chunk = texts[i:i+batch]
        enc = nllb_tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=512)
        enc = {k: v.to(nllb.device) for k, v in enc.items()}
        gen = nllb.generate(**enc, forced_bos_token_id=fb, max_new_tokens=200, num_beams=2)
        out.extend(nllb_tok.batch_decode(gen, skip_special_tokens=True))
        if (i // batch) % 20 == 0: log(f'  translated {i+len(chunk)}/{len(texts)}')
    return out

emb_model = SentenceTransformer(DENSE_MODEL, device=DEV); emb_model.max_seq_length = 512
def encode(texts):
    return emb_model.encode(texts, batch_size=64 if DEV=='cuda' else 16,
                            normalize_embeddings=True, show_progress_bar=False).astype(np.float32)""")

code("""# Cell 3 - translate -> embed -> retrieve (corpus = train UNION val, leave-self-out)
neigh_rows = []; val_eval = {}
for sub in PIVOT_SUBSETS:
    tr = train[train.subset == sub].reset_index(drop=True)
    va = val[val.subset == sub].reset_index(drop=True)
    te = test[test.subset == sub].reset_index(drop=True)
    n_tr, n_va = len(tr), len(va)
    corpus_ids = pd.concat([tr['ID'], va['ID']], ignore_index=True).tolist()
    corpus_q   = pd.concat([tr['input'], va['input']], ignore_index=True).tolist()
    corpus_ans = pd.concat([tr['output'], va['output']], ignore_index=True).tolist()
    corpus_native = corpus_q[:]                      # native questions (for char sim)

    t0 = time.time()
    corpus_en = translate(corpus_q, SRC_LANG[sub])
    test_en   = translate(te['input'].tolist(), SRC_LANG[sub]) if len(te) else []
    log(f'{sub}: translated {len(corpus_en)} corpus + {len(test_en)} test in {time.time()-t0:.0f}s')

    C = encode(corpus_en)                            # translated-English corpus embeddings
    T = encode(test_en) if test_en else np.zeros((0, C.shape[1]), np.float32)

    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2)   # char sim on NATIVE q
    Xc = cv.fit_transform(corpus_native)

    def dump(split, q_emb, native_texts, q_ids, self_offset):
        D = (q_emb @ C.T).astype(np.float32)
        Hc = cosine_similarity(cv.transform(native_texts), Xc).astype(np.float32)
        if self_offset is not None:
            for i in range(len(q_ids)): D[i, self_offset + i] = -np.inf
        top = np.argsort(-D, axis=1)[:, :TOPK]
        for i in range(len(q_ids)):
            for rank, d in enumerate(top[i]):
                neigh_rows.append({'split': split, 'subset': sub, 'query_ID': q_ids[i], 'rank': rank,
                                   'neighbor_ID': corpus_ids[d], 'score': float(D[i, d]),
                                   'dense_sim': float(D[i, d]), 'char_sim': float(Hc[i, d])})
        return top

    dump('train', C[:n_tr], tr['input'].tolist(), tr['ID'].tolist(), 0)
    top_va = dump('val', C[n_tr:], va['input'].tolist(), va['ID'].tolist(), n_tr)
    if len(te): dump('test', T, te['input'].tolist(), te['ID'].tolist(), None)

    refs = va['output'].tolist(); r1 = rl = o3 = 0.0
    for i in range(n_va):
        p = score_pair(refs[i], corpus_ans[top_va[i, 0]]); r1 += p[0]; rl += p[1]
        o3 += max(score_pair(refs[i], corpus_ans[top_va[i, k]])[0] for k in range(3))
    val_eval[sub] = {'n': n_va, 'pivot_R1': r1/n_va, 'pivot_RL': rl/n_va, 'pivot_oracle3_R1': o3/n_va}
    log(f"{sub}: pivot top-1 val R1 {r1/n_va:.4f} RL {rl/n_va:.4f} (compare to NB-A native dense)")
    del C, T, Xc""")

code("""# Cell 4 - write pivot neighbors + results
nb = pd.DataFrame(neigh_rows)
for split in ['train', 'val', 'test']:
    nb[nb.split == split].to_csv(f'{OUT}/neighbors_pivot_{split}.csv', index=False)
    log(f"neighbors_pivot_{split}.csv: {(nb.split==split).sum()} rows")
pd.DataFrame(val_eval).T.reset_index().rename(columns={'index':'subset'}).to_csv(
    f'{OUT}/nbB_val_results.csv', index=False)
print('\\n=== NB-B pivot top-1 copy (val) — compare against NB-A native dense in NB-C ===')
print(pd.DataFrame(val_eval).T.round(4).to_string())
print('\\nWrote neighbors_pivot_{train,val,test}.csv + nbB_val_results.csv')""")

nbk = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
       "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python"}}}
out = Path(__file__).resolve().parent / "nbB_nllb_translate_pivot.ipynb"
out.write_text(json.dumps(nbk, indent=1), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells)")

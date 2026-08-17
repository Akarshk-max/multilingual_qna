#!/usr/bin/env python
"""
Builder for NB-C = `nbC_select_and_build.ipynb` (Kaggle; GPU only for the answer encode).

Consumes NB-A (native dense, all 7 subsets) + NB-B (NLLB pivot, Aka/Lug) and produces the submission.
Reuses the LB-proven Stage-1b ranker (HistGBR over dense top-3) extended to all 7 ROUGE subsets, with
candidate answers drawn from the Train UNION Val corpus.

Steps:
  1. ans_map = answers from Train UNION Val (neighbor_IDs may be train OR val).
  2. Source A/B per Aka/Lug: native dense (NB-A) vs translation pivot (NB-B) on val top-1 R1 -> keep winner.
  3. Candidate ROUGE labels (train leave-self-out supervises ranker; val evaluates).
  4. Features (rank, dense/char sims + gaps, length, answer-centroid) + HistGBR ranker per column.
  5. Per (subset, column) adoption on val: ranker replaces top-1 iff +>=0.005 and no subset drop>0.01.
  6. Build the 2618-row submission: swap TargetR1F1/RLF1 for all 7 ROUGE subsets; rebuild TargetLLM for
     non-English (Aka/Lug/Swa) with the selected real human answer; English TargetLLM + Amh_Eth byte-identical
     to the base file. Audit.

**Attach:** Train.csv, Val.csv, Test.csv, SampleSubmission.csv + NB-A `neighbors_{train,val,test}.csv`
+ NB-B `neighbors_pivot_{train,val,test}.csv` + the base submission `submission_stage1b_ranker.csv`.
GPU ON (answer encode). **Bring back:** `submission_2026-06-14_retrieval.csv`, `nbC_val_results.csv`, `nbC_decision.json`.

Run: python stage3_multiling/build_nbC_select_build.py
"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s})

md("""# NB-C — select (ranker) + build the submission

Turns NB-A/NB-B neighbors into the 2026-06-14 retrieval submission. Dense+ranker for all 7 ROUGE subsets,
candidates from **Train UNION Val**, NLLB pivot for Aka/Lug if it won on val, and a TargetLLM rebuild for
the non-English judge rows. One file out, audited against the base `submission_stage1b_ranker.csv` (LB 0.5831).
""")

code("""# Cell 1 - setup
import warnings, subprocess, sys
warnings.filterwarnings('ignore')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rouge-score'], check=True)

import os, json, time, glob
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rouge_score import rouge_scorer

ROUGE_SUBSETS = ['Eng_Eth', 'Eng_Gha', 'Eng_Ken', 'Eng_Uga', 'Aka_Gha', 'Lug_Uga', 'Swa_Ken']
NONENG       = ['Aka_Gha', 'Lug_Uga', 'Swa_Ken']     # judge column gets the real human answer here
PIVOT_AB     = ['Aka_Gha', 'Lug_Uga']                # native-dense vs NLLB-pivot, val-gated
K = 3
ADOPT_MIN_GAIN = 0.005
ADOPT_MAX_DROP = 0.01
N_JOBS = 4
OUT = '/kaggle/working'
BASE_SUB = 'submission_stage1b_ranker.csv'           # LB 0.5831 — untouched columns copied from here

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def find(f):
    h = sorted(glob.glob(f'/kaggle/input/**/{f}', recursive=True), key=len)
    assert h, f'{f} not found under /kaggle/input'
    return h[0]""")

code("""# Cell 2 - data, Train UNION Val answer map, neighbor sources + per-subset A/B
train = pd.read_csv(find('Train.csv')); val = pd.read_csv(find('Val.csv')); test = pd.read_csv(find('Test.csv'))
sample = pd.read_csv(find('SampleSubmission.csv'))
base = pd.read_csv(find(BASE_SUB))
for d in (train, val): d['output'] = d['output'].astype(str)

# answers indexed by ID across BOTH train and val (neighbor_IDs come from the combined corpus)
corpus = pd.concat([train[['ID', 'output']], val[['ID', 'output']]], ignore_index=True)
ans_map = corpus.drop_duplicates('ID').set_index('ID')['output'].astype(str)
ref_val = val.set_index('ID')['output'].astype(str)
ref_tr  = train.set_index('ID')['output'].astype(str)
ref_map = {'train': ref_tr, 'val': ref_val}
med_words = {s: train.loc[train.subset == s, 'output'].str.split().str.len().median() for s in ROUGE_SUBSETS}

def load_neigh(prefix):
    out = {}
    for split in ['train', 'val', 'test']:
        hits = sorted(glob.glob(f'/kaggle/input/**/{prefix}{split}.csv', recursive=True), key=len)
        out[split] = pd.read_csv(hits[0]) if hits else None
    return out
native = load_neigh('neighbors_')          # NB-A (all 7)
pivot  = load_neigh('neighbors_pivot_')    # NB-B (Aka/Lug) — may be None if NB-B not attached

sc0 = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
def top1_R1(frame, sub):
    f = frame[(frame.subset == sub) & (frame['rank'] == 0)]
    refs = f['query_ID'].map(ref_val).fillna(''); hyp = f['neighbor_ID'].map(ans_map).fillna('')
    v = [sc0.score(r, h)['rouge1'].fmeasure if r and h else 0.0 for r, h in zip(refs, hyp)]
    return float(np.mean(v)) if v else 0.0

# choose source per pivot subset; build the working neighbor frames
src_choice = {}
for sub in ROUGE_SUBSETS:
    use_pivot = False
    if sub in PIVOT_AB and pivot['val'] is not None:
        rn, rp = top1_R1(native['val'], sub), top1_R1(pivot['val'], sub)
        use_pivot = rp >= rn + ADOPT_MIN_GAIN
        log(f"{sub}: native dense R1 {rn:.4f} vs pivot {rp:.4f} -> {'PIVOT' if use_pivot else 'native'}")
    src_choice[sub] = 'pivot' if use_pivot else 'native'

nb = {}
for split in ['train', 'val', 'test']:
    parts = []
    for sub in ROUGE_SUBSETS:
        src = pivot if src_choice[sub] == 'pivot' else native
        parts.append(src[split][src[split].subset == sub])
    nb[split] = pd.concat(parts, ignore_index=True)
    nb[split] = nb[split][nb[split]['rank'] < K].copy()
    log(f"working neighbors_{split}: {len(nb[split])} rows")""")

code("""# Cell 3 - candidate ROUGE labels (train LSO supervises ranker; val evaluates)
def score_many(pairs):
    sc = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    o = []
    for r, h in pairs:
        if not r or not h: o.append((0.0, 0.0)); continue
        s = sc.score(r, h); o.append((s['rouge1'].fmeasure, s['rougeL'].fmeasure))
    return o
def parallel_scores(pairs):
    idx = [c for c in np.array_split(np.arange(len(pairs)), N_JOBS * 8) if len(c)]
    res = Parallel(n_jobs=N_JOBS)(delayed(score_many)([pairs[i] for i in c]) for c in idx)
    return [x for ch in res for x in ch]

for split in ['train', 'val']:
    refs = nb[split]['query_ID'].map(ref_map[split]).fillna('').tolist()
    hyps = nb[split]['neighbor_ID'].map(ans_map).fillna('').tolist()
    t0 = time.time(); lab = parallel_scores(list(zip(refs, hyps)))
    nb[split]['cand_r1'] = [x[0] for x in lab]; nb[split]['cand_rl'] = [x[1] for x in lab]
    log(f'{split} labels: {len(lab)} in {time.time()-t0:.0f}s')

o3 = nb['val'].groupby(['subset', 'query_ID'])['cand_r1'].max().groupby('subset').mean()
nv = nb['val'].groupby('subset')['query_ID'].nunique()
print('oracle@3 R1 by subset:'); print(o3.round(4))
print('weighted oracle@3:', round(float(np.average(o3.loc[nv.index], weights=nv)), 4))""")

code("""# Cell 4 - answer embeddings (BGE-M3) + reference-free features (q_ans_sim OFF for self-containment)
import torch
from sentence_transformers import SentenceTransformer
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
emb = SentenceTransformer('BAAI/bge-m3', device=DEV); emb.max_seq_length = 512

need_ids = pd.unique(pd.concat([nb[s]['neighbor_ID'] for s in ['train','val','test']]))
texts = ans_map.reindex(need_ids).fillna('').tolist()
log(f'encoding {len(need_ids)} candidate answers on {DEV}')
E = emb.encode(texts, batch_size=64 if DEV=='cuda' else 16, normalize_embeddings=True,
               show_progress_bar=False).astype(np.float32)
ans_emb = dict(zip(need_ids, E))

def build_features(sub):
    sub = sub.sort_values(['query_ID', 'rank']).reset_index(drop=True)
    sub['ans_words'] = sub['neighbor_ID'].map(ans_map).str.split().str.len().fillna(0)
    sub['len_dev']   = np.log1p(sub['ans_words']) - np.log1p(sub['subset'].map(med_words))
    sub['is_stub']   = (sub['ans_words'] < 3).astype(int)
    g = sub.groupby('query_ID')
    sub['dense_gap0'] = g['dense_sim'].transform('max') - sub['dense_sim']
    sub['char_gap0']  = g['char_sim'].transform('max') - sub['char_sim']
    t2 = sub[sub['rank'] < 2].pivot_table(index='query_ID', columns='rank', values='dense_sim')
    sub = sub.merge((t2[0] - t2[1]).rename('q_gap01'), left_on='query_ID', right_index=True, how='left')
    sub['q_gap01'] = sub['q_gap01'].fillna(0.0)
    cent = np.zeros(len(sub))
    for qid, grp in sub.groupby('query_ID', sort=False):
        A = np.stack([ans_emb[n] for n in grp['neighbor_ID']]); S = A @ A.T
        cent[grp.index] = (S.sum(1) - np.diag(S)) / max(len(grp) - 1, 1)
    sub['ans_centroid_sim'] = cent
    return sub
for split in ['train', 'val', 'test']:
    nb[split] = build_features(nb[split])
FEATS = ['rank','dense_sim','char_sim','dense_gap0','char_gap0','q_gap01','ans_words','len_dev','ans_centroid_sim']
print('features:', FEATS)""")

code("""# Cell 5 - ranker (HistGBR) + per (subset,column) adoption on val
from sklearn.ensemble import HistGradientBoostingRegressor
nb['train']['neg_rank'] = -nb['train']['rank'].astype(float)
for s in ['val','test']: nb[s]['neg_rank'] = -nb[s]['rank'].astype(float)

Xtr = pd.get_dummies(nb['train'][FEATS + ['subset']], columns=['subset'])
rankers = {}
for tgt in ['cand_r1','cand_rl']:
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0)
    m.fit(Xtr, nb['train'][tgt]); rankers[tgt] = m
for split in ['val','test']:
    X = pd.get_dummies(nb[split][FEATS + ['subset']], columns=['subset']).reindex(columns=Xtr.columns, fill_value=0)
    nb[split]['ranker_r1'] = rankers['cand_r1'].predict(X)
    nb[split]['ranker_rl'] = rankers['cand_rl'].predict(X)

SCORE_COL = {'top1': {'r1':'neg_rank','rl':'neg_rank'}, 'ranker': {'r1':'ranker_r1','rl':'ranker_rl'}}
LAB = {'r1':'cand_r1','rl':'cand_rl'}
def pick(sub, col):
    s = sub[col].astype(float).copy()
    allstub = sub.groupby('query_ID')['is_stub'].transform('min') == 1
    s[(sub['is_stub']==1) & ~allstub] = -np.inf
    idx = s.groupby(sub['query_ID']).idxmax()
    ch = pd.Series(False, index=sub.index); ch.loc[idx] = True
    return ch
def eval_sel(name, col):
    ch = pick(nb['val'], SCORE_COL[name][col])
    per = nb['val'][ch].groupby('subset').agg(n=('query_ID','size'), score=(LAB[col],'mean'))
    return per

# per (subset, column): use ranker iff it beats top-1 by +0.005 with no drop on that subset
decision = {'src_choice': src_choice, 'per_col': {}}
sel_per_subset = {'r1': {}, 'rl': {}}
for col in ['r1','rl']:
    base_per = eval_sel('top1', col); rk_per = eval_sel('ranker', col)
    for sub in ROUGE_SUBSETS:
        b = base_per.loc[sub,'score']; r = rk_per.loc[sub,'score']
        use_ranker = (r - b) >= ADOPT_MIN_GAIN
        sel_per_subset[col][sub] = 'ranker' if use_ranker else 'top1'
    decision['per_col'][col] = {'top1_wtd': round(float(np.average(base_per['score'], weights=base_per['n'])),4),
                                'ranker_wtd': round(float(np.average(rk_per['score'], weights=rk_per['n'])),4),
                                'chosen': sel_per_subset[col]}
    print(f"[{col}] top1 wtd {decision['per_col'][col]['top1_wtd']} | ranker wtd {decision['per_col'][col]['ranker_wtd']}")
    print('   chosen:', sel_per_subset[col])

# final per-subset val score with the chosen selector (what we expect on the board)
val_final = {}
for col in ['r1','rl']:
    rows = []
    for sub in ROUGE_SUBSETS:
        name = sel_per_subset[col][sub]
        ch = pick(nb['val'][nb['val'].subset==sub], SCORE_COL[name][col])
        seg = nb['val'][nb['val'].subset==sub][ch]
        rows.append({'subset':sub,'n':len(seg),'score':seg[LAB[col]].mean()})
    val_final[col] = pd.DataFrame(rows)
    w = val_final[col]['n']
    print(f"FINAL weighted {col}: {float(np.average(val_final[col]['score'], weights=w)):.4f}")
pd.concat([val_final['r1'].assign(col='r1'), val_final['rl'].assign(col='rl')]).to_csv(f'{OUT}/nbC_val_results.csv', index=False)""")

code("""# Cell 6 - apply chosen selectors to TEST -> selected answer per (subset, column)
def selected_test(col):
    out = {}
    for sub in ROUGE_SUBSETS:
        name = sel_per_subset[col][sub]
        seg = nb['test'][nb['test'].subset == sub]
        ch = pick(seg, SCORE_COL[name][col]); sel = seg[ch]
        for _, r in sel.iterrows():
            out[r['query_ID']] = ans_map.get(r['neighbor_ID'], '')
    return out
sel_r1 = selected_test('r1'); sel_rl = selected_test('rl')
log(f'test picks: R1 {len(sel_r1)} | RL {len(sel_rl)} (expect {test[test.subset.isin(ROUGE_SUBSETS)].shape[0]})')""")

code("""# Cell 7 - build submission + audit
sub = base.copy()
test_sub = test.set_index('ID')['subset']
changed_r1 = changed_rl = changed_llm = 0
for tid in test['ID']:
    s = test_sub[tid]
    if s not in ROUGE_SUBSETS: continue
    m = sub['ID'] == tid
    a_r1 = sel_r1.get(tid, ''); a_rl = sel_rl.get(tid, '')
    if a_r1 and len(a_r1.split()) >= 1:
        sub.loc[m, 'TargetR1F1'] = a_r1; changed_r1 += 1
    if a_rl and len(a_rl.split()) >= 1:
        sub.loc[m, 'TargetRLF1'] = a_rl; changed_rl += 1
    if s in NONENG and a_r1:                 # rebuild non-English judge column with the real human answer
        sub.loc[m, 'TargetLLM'] = a_r1; changed_llm += 1

audit = []
audit.append(f'rows: {len(sub)} (expect 2618)')
audit.append(f"ID order == SampleSubmission: {bool((sub['ID']==sample['ID']).all())}")
empties = int(sub.isna().sum().sum()) + int((sub.astype(str)=='').sum().sum())
audit.append(f'empty/NaN cells: {empties}')
audit.append(f'TargetR1F1 changed: {changed_r1} | TargetRLF1 changed: {changed_rl} | non-Eng TargetLLM changed: {changed_llm}')
# English TargetLLM + Amh must be byte-identical to base
eng_mask = test.set_index('ID').loc[sub['ID'],'subset'].isin(['Eng_Eth','Eng_Gha','Eng_Ken','Eng_Uga']).values
d_eng_llm = int((sub.loc[eng_mask,'TargetLLM'].astype(str).values != base.loc[eng_mask,'TargetLLM'].astype(str).values).sum())
audit.append(f'English TargetLLM changed (expect 0): {d_eng_llm}')
amh_mask = test.set_index('ID').loc[sub['ID'],'subset'].eq('Amh_Eth').values
d_amh = int((sub.loc[amh_mask].astype(str).values != base.loc[amh_mask].astype(str).values).sum())
audit.append(f'Amh_Eth cells changed (expect 0): {d_amh}')
short = int((sub['TargetR1F1'].astype(str).str.split().str.len() < 1).sum())
audit.append(f'TargetR1F1 empty-word rows: {short}')
ok = (len(sub)==2618 and (sub['ID']==sample['ID']).all() and empties==0 and d_eng_llm==0 and d_amh==0)
audit.append('AUDIT PASSED' if ok else 'AUDIT FAILED')
print('\\n'.join(audit))
with open(f'{OUT}/nbC_decision.json','w') as f: json.dump(decision, f, indent=2)
if ok:
    sub.to_csv(f'{OUT}/submission_2026-06-14_retrieval.csv', index=False)
    print('\\nwrote submission_2026-06-14_retrieval.csv')
else:
    print('\\nNOT WRITING — fix audit first')""")

nbk = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
       "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python"}}}
out = Path(__file__).resolve().parent / "nbC_select_and_build.ipynb"
out.write_text(json.dumps(nbk, indent=1), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells)")

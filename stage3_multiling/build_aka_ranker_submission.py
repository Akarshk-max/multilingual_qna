#!/usr/bin/env python
"""
Akan ranker submission — selection over the dense top-3 (Stage-1b recipe, CPU features only).

Akan answers diverge lexically, so blind top-1 copy leaves the oracle gap on the table:
  top-1 R1 0.4015 | oracle@3 0.4611. A HistGBR ranker trained on leave-self-out TRAIN labels picks a
  better candidate per query (val R1 0.4223, +0.0209). Features are GPU-free (no ans_centroid_sim):
  rank, dense_sim, char_sim, dense/char gap-to-best, q_gap01, ans_words, len_dev.

Swaps ONLY Aka_Gha TargetR1F1/RLF1 (ranker-selected native answer) vs the current best; TargetLLM +
all other rows byte-identical. Supersedes the top-1 pivot submission. Per-column adoption: ranker is
used only if it beats top-1 on val by >= +0.005 (else that column falls back to top-1).

Usage: python stage3_multiling/build_aka_ranker_submission.py [NBA_DIR] [BASE_CSV]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rouge_score import rouge_scorer
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
SUBSET = 'Aka_Gha'; N_TEST = 492
CHAR = {'R1': 0.3843, 'RL': 0.2183}      # live Stage-0 char-copy val baseline
K = 3; ADOPT = 0.005
NBA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'notebooks'/'akan_fixes'/'outputs'
BASE = Path(sys.argv[2]) if len(sys.argv) > 2 else (
    ROOT/'submissions'/'submission_lug_pivot.csv')
OUT = ROOT/'submissions'/'submission_aka_gha_ranker.csv'
DATA = ROOT/'src'/'data'
F = ['rank','dense_sim','char_sim','dense_gap0','char_gap0','q_gap01','ans_words','len_dev']
SC = rouge_scorer.RougeScorer(['rouge1','rougeL'], use_stemmer=True)
def sc(a,b):
    if not a or not b: return 0.0,0.0
    s=SC.score(a,b); return s['rouge1'].fmeasure, s['rougeL'].fmeasure

def main():
    tr=pd.read_csv(DATA/'Train.csv',dtype=str,keep_default_na=False)
    va=pd.read_csv(DATA/'Val.csv',dtype=str,keep_default_na=False)
    te=pd.read_csv(DATA/'Test.csv',dtype=str,keep_default_na=False)
    base=pd.read_csv(BASE,dtype=str,keep_default_na=False)
    sample=pd.read_csv(DATA/'SampleSubmission.csv',dtype=str,keep_default_na=False)
    ans=pd.concat([tr[['ID','output']],va[['ID','output']]]).drop_duplicates('ID').set_index('ID')['output'].to_dict()
    ref={'train':tr.set_index('ID')['output'].to_dict(),'val':va.set_index('ID')['output'].to_dict()}
    medw=tr[tr.subset==SUBSET]['output'].str.split().str.len().median()

    def prep(split, labeled):
        nb=pd.read_csv(NBA/f'neighbors_{split}.csv')
        nb=nb[(nb.subset==SUBSET)&(nb['rank']<K)].sort_values(['query_ID','rank']).reset_index(drop=True)
        nb['ans_words']=nb['neighbor_ID'].map(lambda i: len(ans.get(i,'').split()))
        nb['len_dev']=np.log1p(nb['ans_words'])-np.log1p(medw)
        g=nb.groupby('query_ID')
        nb['dense_gap0']=g['dense_sim'].transform('max')-nb['dense_sim']
        nb['char_gap0']=g['char_sim'].transform('max')-nb['char_sim']
        p=nb[nb['rank']<2].pivot_table(index='query_ID',columns='rank',values='dense_sim')
        nb=nb.merge((p[0]-p[1]).rename('q_gap01'),left_on='query_ID',right_index=True,how='left')
        nb['q_gap01']=nb['q_gap01'].fillna(0.0)
        if labeled:
            r=ref[split]; lab=[sc(r.get(q,''),ans.get(n,'')) for q,n in zip(nb['query_ID'],nb['neighbor_ID'])]
            nb['cand_r1']=[x[0] for x in lab]; nb['cand_rl']=[x[1] for x in lab]
        return nb
    trn=prep('train',True); val=prep('val',True); tst=prep('test',False)

    rankers={}
    for tgt in ['cand_r1','cand_rl']:
        rankers[tgt]=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.06,random_state=0).fit(trn[F],trn[tgt])
    for df in (val,tst):
        df['pred_r1']=rankers['cand_r1'].predict(df[F]); df['pred_rl']=rankers['cand_rl'].predict(df[F])

    def pick(df, by):                       # one chosen row per query
        return df.loc[df.groupby('query_ID')[by].idxmax()]
    # per-column adoption on val
    chosen={}
    print(f'base={BASE.name}\n=== {SUBSET} val: ranker vs top-1 ===')
    for col,(pred,lab,cb) in {'R1':('pred_r1','cand_r1',CHAR['R1']),'RL':('pred_rl','cand_rl',CHAR['RL'])}.items():
        t1=val[val['rank']==0][lab].mean(); rk=pick(val,pred)[lab].mean()
        chosen[col]='ranker' if (rk-t1)>=ADOPT else 'top1'
        print(f"  {col}: top1 {t1:.4f} | ranker {rk:.4f} ({rk-t1:+.4f}) -> use {chosen[col]} | char {cb:.4f} -> gain {(rk if chosen[col]=='ranker' else t1)-cb:+.4f}")
    valR1=pick(val,'pred_r1' if chosen['R1']=='ranker' else 'rank' )  # noqa (rank min not max) handled below
    # final val per chosen selector
    finalR1=(pick(val,'pred_r1')['cand_r1'].mean() if chosen['R1']=='ranker' else val[val['rank']==0]['cand_r1'].mean())
    finalRL=(pick(val,'pred_rl')['cand_rl'].mean() if chosen['RL']=='ranker' else val[val['rank']==0]['cand_rl'].mean())
    w=N_TEST/2618; dLB=0.37*w*(finalR1-CHAR['R1'])+0.37*w*(finalRL-CHAR['RL'])
    print(f"  -> projected LB delta vs char: {dLB:+.4f} (judge flat)")

    # apply to TEST
    def test_answer(col_pred, use):
        if use=='ranker': selrows=pick(tst,col_pred)
        else: selrows=tst[tst['rank']==0]
        return {r['query_ID']:ans.get(r['neighbor_ID'],'') for _,r in selrows.iterrows()}
    a_r1=test_answer('pred_r1',chosen['R1']); a_rl=test_answer('pred_rl',chosen['RL'])

    test_sub=te.set_index('ID')['subset'].to_dict()
    sub=base.copy(); ch=0
    for tid in te[te.subset==SUBSET]['ID']:
        m=sub['ID']==tid
        x=a_r1.get(tid,''); y=a_rl.get(tid,'')
        if x and len(x.split())>=1: sub.loc[m,'TargetR1F1']=x
        if y and len(y.split())>=1: sub.loc[m,'TargetRLF1']=y
        ch+=1
    # audit
    is_sub=base['ID'].isin(set(te[te.subset==SUBSET]['ID'])).values
    empties=int((sub.astype(str)=='').values.sum())
    d_llm=int((sub['TargetLLM'].values!=base['TargetLLM'].values).sum())
    d_other=int((sub.loc[~is_sub].values!=base.loc[~is_sub].values).sum())
    ok=(len(sub)==2618 and (sub['ID']==sample['ID']).all() and empties==0 and d_llm==0 and d_other==0 and ch==N_TEST)
    print('\n=== AUDIT ===')
    print(f'  rows {len(sub)} | IDorder {bool((sub["ID"]==sample["ID"]).all())} | empty {empties} | '
          f'Aka changed {ch}/{N_TEST} | TargetLLM Δ {d_llm} | other Δ {d_other} -> {"PASS" if ok else "FAIL"}')
    if ok and dLB>0:
        sub.to_csv(OUT,index=False); print(f'\nwrote {OUT}')
    else:
        print('\nNOT WRITING'+(' — audit failed' if not ok else ' — no projected gain'))

if __name__=='__main__':
    main()

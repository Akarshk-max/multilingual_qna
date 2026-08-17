#!/usr/bin/env python
"""
Build a non-English ONE-VARIABLE submission from NB-A (multiling_dense_retrieval) outputs.

Generalises build_lug_submission.py to any non-English subset. Swaps TargetR1F1 + TargetRLF1 for ONE
subset's TEST rows to the top-1 retrieved neighbour's NATIVE answer (the chosen pivot/native variant NB-A
baked into neighbors_*.csv). Leaves TargetLLM (judge) and every other row BYTE-IDENTICAL to the base file,
so any LB delta is 100% that subset's ROUGE effect.

Chains on the CURRENT best by default (so each subset stays one-variable vs the live board):
  base = submissions/submission_lug_pivot.csv (LB 0.591092) if present, else submission_stage1b_ranker.csv.

Usage:
    python stage3_multiling/build_noneng_submission.py <SUBSET> <NBA_OUTPUT_DIR> [BASE_CSV]
    e.g. python stage3_multiling/build_noneng_submission.py Aka_Gha notebooks/akan_fixes/outputs
"""
import sys, glob
from pathlib import Path
import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / 'src' / 'data' / 'SampleSubmission.csv'
TRAIN  = ROOT / 'src' / 'data' / 'Train.csv'
VAL    = ROOT / 'src' / 'data' / 'Val.csv'
TEST   = ROOT / 'src' / 'data' / 'Test.csv'

# live source per subset = Stage-0 char top-1 copy (val R1/RL) — the bar each pivot must beat on the board.
CHAR_BASELINE = {
    'Lug_Uga': {'R1': 0.5377, 'RL': 0.4994},
    'Aka_Gha': {'R1': 0.3843, 'RL': 0.2183},
    'Swa_Ken': {'R1': 0.6085, 'RL': 0.5648},
}
N_TEST = {'Lug_Uga': 374, 'Aka_Gha': 492, 'Swa_Ken': 229}

SCORER = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
def score(ref, hyp):
    if not ref or not hyp: return 0.0, 0.0
    s = SCORER.score(ref, hyp); return s['rouge1'].fmeasure, s['rougeL'].fmeasure

def find_neigh(d, split):
    hits = sorted(glob.glob(f'{d}/**/neighbors_{split}.csv', recursive=True), key=len)
    assert hits, f'neighbors_{split}.csv not found under {d}'
    return pd.read_csv(hits[0])

def top1_per_query(nb_split, subset, ans_map):
    f = nb_split[nb_split.subset == subset].sort_values(['query_ID', 'rank'])
    out = {}
    for qid, grp in f.groupby('query_ID', sort=False):
        for _, r in grp.iterrows():
            a = ans_map.get(r['neighbor_ID'], '')
            if isinstance(a, str) and len(a.split()) >= 1:
                out[qid] = a; break
        out.setdefault(qid, '')
    return out

def default_base():
    lug = ROOT / 'submissions' / 'submission_lug_pivot.csv'
    return lug if lug.exists() else ROOT / 'submissions' / 'submission_stage1b_ranker.csv'

def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    SUBSET  = sys.argv[1]
    nba_dir = sys.argv[2]
    base_csv = Path(sys.argv[3]) if len(sys.argv) > 3 else default_base()
    assert SUBSET in CHAR_BASELINE, f'no char baseline registered for {SUBSET}'
    cb = CHAR_BASELINE[SUBSET]
    out_csv = ROOT / 'submissions' / f'submission_{SUBSET.lower()}_pivot.csv'
    print(f'subset={SUBSET} | base={base_csv.name} | NB-A dir={nba_dir}\n')

    train = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    val   = pd.read_csv(VAL,   dtype=str, keep_default_na=False)
    test  = pd.read_csv(TEST,  dtype=str, keep_default_na=False)
    base  = pd.read_csv(base_csv, dtype=str, keep_default_na=False)
    sample= pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)

    corpus = pd.concat([train[['ID','output']], val[['ID','output']]], ignore_index=True)
    ans_map = corpus.drop_duplicates('ID').set_index('ID')['output'].astype(str).to_dict()
    ref_val = val.set_index('ID')['output'].astype(str).to_dict()

    nb_test = find_neigh(nba_dir, 'test'); nb_val = find_neigh(nba_dir, 'val')
    variant = nb_test[nb_test.subset == SUBSET]['variant'].iloc[0] if 'variant' in nb_test.columns else '?'
    print(f"NB-A chosen variant for {SUBSET}: {variant}")

    # ---- VAL projection (leave-self-out top-1) vs char baseline ----
    val_pick = top1_per_query(nb_val, SUBSET, ans_map)
    r1 = rl = 0.0; n = 0
    for qid, hyp in val_pick.items():
        ref = ref_val.get(qid, '')
        if not ref: continue
        a, b = score(ref, hyp); r1 += a; rl += b; n += 1
    r1 /= n; rl /= n
    print(f"\n=== {SUBSET} VAL projection (top-1 copy, n={n}) ===")
    print(f"  pivot/native dense : R1 {r1:.4f}  RL {rl:.4f}")
    print(f"  char baseline (cur): R1 {cb['R1']:.4f}  RL {cb['RL']:.4f}")
    print(f"  gain over char     : R1 {r1-cb['R1']:+.4f}  RL {rl-cb['RL']:+.4f}")
    clears = r1 >= cb['R1'] + 0.005
    if not clears:
        print("  ⚠️  Below the +0.005 adoption bar — retrieval does NOT beat char on this subset's val.")
        print("      Do NOT submit; investigate before swapping.")
    else:
        w = N_TEST[SUBSET] / 2618
        d_r1f1 = w*(r1-cb['R1']); d_rlf1 = w*(rl-cb['RL']); d_lb = 0.37*d_r1f1 + 0.37*d_rlf1
        base_lb = {'submission_lug_pivot.csv': 0.591092}.get(base_csv.name, None)
        proj = f" (~{base_lb + d_lb:.4f})" if base_lb else ""
        print(f"  ✅ clears the bar. Rough LB: R1F1 {d_r1f1:+.4f}, RLF1 {d_rlf1:+.4f} => ~{d_lb:+.4f} LB{proj}; judge flat.")

    # ---- BUILD: swap ONLY this subset's ROUGE columns ----
    test_sub = test.set_index('ID')['subset'].to_dict()
    test_pick = top1_per_query(nb_test, SUBSET, ans_map)
    sub = base.copy(); changed = 0
    for tid, ans in test_pick.items():
        if test_sub.get(tid) != SUBSET or not ans: continue
        m = sub['ID'] == tid
        sub.loc[m, 'TargetR1F1'] = ans; sub.loc[m, 'TargetRLF1'] = ans; changed += 1

    # ---- AUDIT ----
    sub_ids = {i for i, s in test_sub.items() if s == SUBSET}
    is_sub = base['ID'].isin(sub_ids).values
    a = []
    a.append(f'rows: {len(sub)} (expect 2618)')
    a.append(f"ID order == SampleSubmission: {bool((sub['ID']==sample['ID']).all())}")
    empties = int((sub.astype(str) == '').values.sum())
    a.append(f'empty cells: {empties}')
    a.append(f'{SUBSET} TargetR1F1/RLF1 rows changed: {changed} (expect {N_TEST[SUBSET]})')
    d_llm = int((sub['TargetLLM'].values != base['TargetLLM'].values).sum())
    a.append(f'TargetLLM changed anywhere (expect 0): {d_llm}')
    d_other = int((sub.loc[~is_sub].values != base.loc[~is_sub].values).sum())
    a.append(f'other-subset cells changed (expect 0): {d_other}')
    short = int((sub.loc[is_sub, 'TargetR1F1'].str.split().str.len() < 1).sum())
    a.append(f'{SUBSET} TargetR1F1 empty-word rows (expect 0): {short}')
    ok = (len(sub)==2618 and (sub['ID']==sample['ID']).all() and empties==0 and d_llm==0
          and d_other==0 and changed==N_TEST[SUBSET] and short==0)
    a.append('AUDIT PASSED' if ok else 'AUDIT FAILED')
    print('\n=== AUDIT ===\n' + '\n'.join('  ' + x for x in a))

    if ok and clears:
        sub.to_csv(out_csv, index=False); print(f'\nwrote {out_csv}')
    elif not ok:
        print('\nNOT WRITING — fix audit first')
    else:
        print('\nNOT WRITING — val below adoption bar (see warning above)')

if __name__ == '__main__':
    main()

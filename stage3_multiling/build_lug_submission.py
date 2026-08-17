#!/usr/bin/env python
"""
Build the LUGANDA-ONLY, one-variable submission from NB-A (multiling_dense_retrieval) outputs.

Design (matches Stage-1/1b's clean LB reads):
  - Swap TargetR1F1 + TargetRLF1 for the 374 Lug_Uga TEST rows to the **top-1** retrieved
    neighbour's NATIVE Luganda answer (retrieval-and-paste; pivot or native variant — whichever
    NB-A picked on val and baked into neighbors_*.csv).
  - Leave TargetLLM (the judge column) and every non-Luganda row BYTE-IDENTICAL to the base file.
    => any LB delta is 100% the Luganda translation-pivot ROUGE effect; judge stays flat.

Also prints the VAL projection (leave-self-out top-1) vs the char-copy baseline (R1 0.5377 / RL 0.4994),
so we know the expected LB move BEFORE submitting.

Usage:
    python stage3_multiling/build_lug_submission.py [NBA_OUTPUT_DIR]
    # NBA_OUTPUT_DIR holds neighbors_test.csv + neighbors_val.csv from NB-A.
    # Default: stage3_multiling/nba_outputs/
"""
import sys, glob
from pathlib import Path
import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent.parent
SUBSET = 'Lug_Uga'
BASE   = ROOT / 'submissions' / 'submission_stage1b_ranker.csv'   # LB 0.5831
SAMPLE = ROOT / 'src' / 'data' / 'SampleSubmission.csv'
TRAIN  = ROOT / 'src' / 'data' / 'Train.csv'
VAL    = ROOT / 'src' / 'data' / 'Val.csv'
TEST   = ROOT / 'src' / 'data' / 'Test.csv'
OUT    = ROOT / 'submissions' / 'submission_lug_pivot.csv'
CHAR_BASELINE = {'R1': 0.5377, 'RL': 0.4994}   # current Lug source (Stage-0 char top-1 copy, val)

SCORER = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
def score(ref, hyp):
    if not ref or not hyp: return 0.0, 0.0
    s = SCORER.score(ref, hyp); return s['rouge1'].fmeasure, s['rougeL'].fmeasure

def find_neigh(d, split):
    hits = sorted(glob.glob(f'{d}/**/neighbors_{split}.csv', recursive=True), key=len)
    assert hits, f'neighbors_{split}.csv not found under {d}'
    return pd.read_csv(hits[0])

def top1_per_query(nb_split, ans_map):
    """For each Lug query, the rank-0 (top-1) neighbour's native answer, with a stub guard
    that walks to the next rank if the answer is empty."""
    f = nb_split[nb_split.subset == SUBSET].sort_values(['query_ID', 'rank'])
    out = {}
    for qid, grp in f.groupby('query_ID', sort=False):
        for _, r in grp.iterrows():
            a = ans_map.get(r['neighbor_ID'], '')
            if isinstance(a, str) and len(a.split()) >= 1:
                out[qid] = a; break
        out.setdefault(qid, '')
    return out

def main():
    nba_dir = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'stage3_multiling' / 'nba_outputs')
    print(f'NB-A outputs dir: {nba_dir}\n')

    train = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    val   = pd.read_csv(VAL,   dtype=str, keep_default_na=False)
    test  = pd.read_csv(TEST,  dtype=str, keep_default_na=False)
    base  = pd.read_csv(BASE,  dtype=str, keep_default_na=False)
    sample= pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)

    # answers indexed by ID over the Train UNION Val corpus (neighbour_IDs come from there)
    corpus = pd.concat([train[['ID', 'output']], val[['ID', 'output']]], ignore_index=True)
    ans_map = corpus.drop_duplicates('ID').set_index('ID')['output'].astype(str).to_dict()
    ref_val = val.set_index('ID')['output'].astype(str).to_dict()

    nb_test = find_neigh(nba_dir, 'test')
    nb_val  = find_neigh(nba_dir, 'val')
    variant = nb_test[nb_test.subset == SUBSET]['variant'].iloc[0] if 'variant' in nb_test.columns else '?'
    print(f"NB-A chosen variant for {SUBSET}: {variant}")

    # ---- VAL projection (leave-self-out top-1) vs char baseline ----
    val_pick = top1_per_query(nb_val, ans_map)
    r1 = rl = 0.0; n = 0
    for qid, hyp in val_pick.items():
        ref = ref_val.get(qid, '')
        if not ref: continue
        a, b = score(ref, hyp); r1 += a; rl += b; n += 1
    r1 /= n; rl /= n
    print(f"\n=== Lug_Uga VAL projection (top-1 copy, n={n}) ===")
    print(f"  pivot/native dense : R1 {r1:.4f}  RL {rl:.4f}")
    print(f"  char baseline (cur): R1 {CHAR_BASELINE['R1']:.4f}  RL {CHAR_BASELINE['RL']:.4f}")
    print(f"  gain over char     : R1 {r1-CHAR_BASELINE['R1']:+.4f}  RL {rl-CHAR_BASELINE['RL']:+.4f}")
    if r1 < CHAR_BASELINE['R1'] + 0.005:
        print("  ⚠️  Below the +0.005 adoption bar — retrieval does NOT beat char on Luganda val.")
        print("      Do NOT submit; the translation pivot didn't help. Investigate before swapping.")
    else:
        # rough LB math: Lug = 374/2618 of test rows
        w = 374 / 2618
        d_r1f1 = w * (r1 - CHAR_BASELINE['R1']); d_rlf1 = w * (rl - CHAR_BASELINE['RL'])
        d_lb = 0.37 * d_r1f1 + 0.37 * d_rlf1
        print(f"  ✅ clears the bar. Rough LB projection: R1F1 {d_r1f1:+.4f}, RLF1 {d_rlf1:+.4f}"
              f"  => ~{d_lb:+.4f} LB  (0.5831 -> ~{0.5831 + d_lb:.4f}); judge flat.")

    # ---- BUILD: swap ONLY Lug ROUGE columns ----
    test_sub = test.set_index('ID')['subset'].to_dict()
    test_pick = top1_per_query(nb_test, ans_map)
    sub = base.copy()
    changed = 0
    for tid, ans in test_pick.items():
        if test_sub.get(tid) != SUBSET or not ans: continue
        m = sub['ID'] == tid
        sub.loc[m, 'TargetR1F1'] = ans
        sub.loc[m, 'TargetRLF1'] = ans
        changed += 1

    # ---- AUDIT (one-variable invariants) ----
    lug_ids = {i for i, s in test_sub.items() if s == SUBSET}
    is_lug = base['ID'].isin(lug_ids).values
    a = []
    a.append(f'rows: {len(sub)} (expect 2618)')
    a.append(f"ID order == SampleSubmission: {bool((sub['ID'] == sample['ID']).all())}")
    empties = int((sub.astype(str) == '').values.sum())
    a.append(f'empty cells: {empties}')
    a.append(f'Lug TargetR1F1/RLF1 rows changed: {changed} (expect 374)')
    # TargetLLM byte-identical everywhere
    d_llm = int((sub['TargetLLM'].values != base['TargetLLM'].values).sum())
    a.append(f'TargetLLM changed anywhere (expect 0): {d_llm}')
    # every non-Lug row byte-identical across all columns
    d_noneng = int((sub.loc[~is_lug].values != base.loc[~is_lug].values).sum())
    a.append(f'non-Luganda cells changed (expect 0): {d_noneng}')
    short = int((sub.loc[is_lug, 'TargetR1F1'].str.split().str.len() < 1).sum())
    a.append(f'Lug TargetR1F1 empty-word rows (expect 0): {short}')
    ok = (len(sub) == 2618 and (sub['ID'] == sample['ID']).all() and empties == 0
          and d_llm == 0 and d_noneng == 0 and changed == 374 and short == 0)
    a.append('AUDIT PASSED' if ok else 'AUDIT FAILED')
    print('\n=== AUDIT ===\n' + '\n'.join('  ' + x for x in a))

    if ok and r1 >= CHAR_BASELINE['R1'] + 0.005:
        sub.to_csv(OUT, index=False)
        print(f'\nwrote {OUT}')
    elif not ok:
        print('\nNOT WRITING — fix audit first')
    else:
        print('\nNOT WRITING — val below adoption bar (see warning above)')

if __name__ == '__main__':
    main()

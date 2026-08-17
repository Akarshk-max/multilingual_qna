#!/usr/bin/env python
"""
Swahili pivot swap onto the 0.619392 identical-columns best — RULE-COMPLIANT.

The 0.619392 win came from the LLM-judge column, which only works because all 3 Target
columns are identical (competition rule). So for the Swahili rows we must swap the pivot
answer into ALL THREE columns, not just the two ROUGE columns.

- Base       = submissions/submission_best_identical_cols.csv  (LB 0.619392, all 3 cols identical)
- Pivot ans  = the Swahili dense-pivot top-1 answer, read from submission_swa_ken_ranker.csv
               (its TargetR1F1 == TargetRLF1 for Swa rows because the ranker fell back to top-1)
- Output     = submissions/submission_swa_identical_on_619.csv

Only the 229 Swa_Ken rows change; every other row byte-identical to the 0.619 base.
Every row in the output has TargetR1F1 == TargetRLF1 == TargetLLM (rule-compliant).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
SUB  = ROOT / 'submissions'
DATA = ROOT / 'src' / 'data'
COLS = ['TargetR1F1', 'TargetRLF1', 'TargetLLM']

base   = pd.read_csv(SUB / 'submission_best_identical_cols.csv', dtype=str, keep_default_na=False)
swa    = pd.read_csv(SUB / 'submission_swa_ken_ranker.csv',      dtype=str, keep_default_na=False)
test   = pd.read_csv(DATA / 'Test.csv',          dtype=str, keep_default_na=False)
sample = pd.read_csv(DATA / 'SampleSubmission.csv', dtype=str, keep_default_na=False)

swa_ids = set(test[test.subset == 'Swa_Ken']['ID'])
print(f'Swa_Ken test rows: {len(swa_ids)}')

# 0) sanity: base is fully identical-columns already
base_noniden = ((base['TargetR1F1'] != base['TargetRLF1']) |
                (base['TargetR1F1'] != base['TargetLLM'])).sum()
print(f'base rows where 3 cols NOT identical: {base_noniden}  (must be 0)')

# 1) pivot answer per Swa row, from the ranker file's ROUGE columns
swa_r1 = swa.set_index('ID')['TargetR1F1'].to_dict()
swa_rl = swa.set_index('ID')['TargetRLF1'].to_dict()
disagree = [i for i in swa_ids if swa_r1.get(i, '') != swa_rl.get(i, '')]
print(f'Swa rows where ranker R1F1 != RLF1 (should be 0 — ranker fell back to top-1): {len(disagree)}')
pivot = {i: swa_r1[i] for i in swa_ids}

# 2) build: set ALL 3 cols = pivot answer on Swa rows only
out = base.copy()
changed = 0
for i in swa_ids:
    m = out['ID'] == i
    ans = pivot[i]
    if ans and len(ans.split()) >= 1 and out.loc[m, 'TargetR1F1'].iloc[0] != ans:
        for c in COLS:
            out.loc[m, c] = ans
        changed += 1

# 3) AUDIT
ident_all   = ((out['TargetR1F1'] == out['TargetRLF1']) & (out['TargetR1F1'] == out['TargetLLM'])).all()
non_swa     = ~out['ID'].isin(swa_ids)
other_delta = int((out.loc[non_swa, COLS].values != base.loc[non_swa, COLS].values).sum())
swa_delta   = int((out[out['ID'].isin(swa_ids)][COLS].values != base[base['ID'].isin(swa_ids)][COLS].values).any(axis=1).sum())
empties     = int((out[COLS].astype(str) == '').values.sum())
id_order    = bool((out['ID'] == sample['ID']).all())
ok = (len(out) == 2618 and id_order and empties == 0 and other_delta == 0 and ident_all)

print('\n=== AUDIT ===')
print(f'  rows                : {len(out)}  (want 2618)')
print(f'  ID order == sample  : {id_order}')
print(f'  empty cells         : {empties}')
print(f'  all 3 cols identical: {ident_all}  (RULE)')
print(f'  Swa rows changed    : {changed} / {len(swa_ids)}')
print(f'  Swa rows differing  : {swa_delta}')
print(f'  non-Swa cells delta : {other_delta}  (want 0)')
print(f'  -> {"PASS" if ok else "FAIL"}')

if ok:
    OUT = SUB / 'submission_swa_identical_on_619.csv'
    out.to_csv(OUT, index=False)
    print(f'\nwrote {OUT}')
    # compare to the pre-existing swa_identical file, if any
    pre = SUB / 'submission_swa_identical.csv'
    if pre.exists():
        old = pd.read_csv(pre, dtype=str, keep_default_na=False)
        same = old.equals(out[old.columns]) if list(old.columns) == ['ID'] + COLS or set(old.columns) == set(out.columns) else 'cols differ'
        print(f'existing submission_swa_identical.csv identical to new file? {same}')
else:
    print('\nNOT WRITING — audit failed')

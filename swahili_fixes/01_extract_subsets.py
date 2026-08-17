#!/usr/bin/env python
"""
Extract the Swa_Ken slice from the full Train/Val/Test CSVs into self-contained per-split CSVs.

Build-time step (run once on the machine that has src/data/). The resulting swahili_csvs/ are what get
zipped and shipped — the retrieval script and docx tools read ONLY these, never the full corpus.

Out: swahili_fixes/swahili_csvs/{Train,Val,Test}_Swa_Ken.csv
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'src' / 'data'
OUT  = HERE / 'swahili_csvs'
OUT.mkdir(parents=True, exist_ok=True)
SUBSET = 'Swa_Ken'

for split in ['Train', 'Val', 'Test']:
    df = pd.read_csv(DATA / f'{split}.csv', dtype=str, keep_default_na=False)
    sw = df[df['subset'] == SUBSET].reset_index(drop=True)
    sw.to_csv(OUT / f'{split}_{SUBSET}.csv', index=False, encoding='utf-8')
    print(f'{split:5s} {SUBSET}: {len(sw):4d} rows  cols={list(sw.columns)}  -> {OUT.name}/{split}_{SUBSET}.csv')
print('\ndone.')

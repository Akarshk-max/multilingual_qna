#!/usr/bin/env python
"""
Translated DOCX (from Google Translate) -> outputs/swa_questions_translated_gt.csv

Rebuilds ID -> question_en from the Google-translated .docx files. Self-contained: reads the native
slices in swahili_csvs/ (not the full corpus) and the {split}_id_order.csv alignment fallback.

Mapping is POSITIONAL (the table guarantees row order = our source order), with the ID cell as a
cross-check — Google leaves alphanumeric IDs alone, but if it ever mangles one, position still wins.

Usage:
    python 03_docx_to_csv.py <DIR_WITH_TRANSLATED_DOCX>
    # filenames must keep the split prefix: Test_*, Val_*, Train_*part1.. (any order).
Outputs swahili_fixes/outputs/swa_questions_translated_gt.csv + a quality summary.
"""
import sys, re
from pathlib import Path
import pandas as pd
from docx import Document

HERE  = Path(__file__).resolve().parent
SRC   = HERE / 'swahili_csvs'                 # native ID/question/answer slices
ORDER = HERE / 'swahili_docx'                 # holds {split}_id_order.csv
OUT   = HERE / 'outputs' / 'swa_questions_translated_gt.csv'
SUBSET = 'Swa_Ken'

def read_table_rows(path):
    doc = Document(path)
    assert doc.tables, f'no table found in {path.name}'
    t = doc.tables[0]
    return [(r.cells[0].text.strip(), r.cells[1].text.strip()) for r in t.rows[1:]]  # skip header

def part_key(name):
    m = re.search(r'part(\d+)of\d+', name)
    return int(m.group(1)) if m else 0

def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    d = Path(sys.argv[1])
    docx_files = sorted(d.glob('*.docx'))
    assert docx_files, f'no .docx under {d}'

    by_split = {'Test': [], 'Val': [], 'Train': []}
    for f in docx_files:
        for s in by_split:
            if f.name.startswith(s):
                by_split[s].append(f); break
    for s in by_split:
        by_split[s].sort(key=lambda p: part_key(p.name))

    frames = []
    for split in ['Train', 'Val', 'Test']:
        files = by_split[split]
        if not files:
            print(f'WARNING: no docx for {split} — skipping'); continue
        parsed = []
        for f in files:
            parsed += read_table_rows(f)
        order_ids = pd.read_csv(ORDER / f'{split}_id_order.csv', dtype=str)['ID'].tolist()
        if len(parsed) != len(order_ids):
            print(f'FAIL {split}: parsed {len(parsed)} rows but expected {len(order_ids)} — '
                  f'alignment broken (Google added/dropped rows). Inspect {[f.name for f in files]}.')
            sys.exit(2)
        id_cells = [p[0] for p in parsed]; ens = [p[1] for p in parsed]
        mism = sum(a != b for a, b in zip(id_cells, order_ids))
        if mism:
            print(f'   {split}: {mism}/{len(order_ids)} ID cells altered by Google — using POSITIONAL order (authoritative).')
        frames.append(pd.DataFrame({'ID': order_ids, 'split': split.lower(), 'question_en': ens}))

    gt = pd.concat(frames, ignore_index=True)

    # attach subset + original question from the native slices (by ID)
    src = []
    for split in ['Train', 'Val', 'Test']:
        s = pd.read_csv(SRC / f'{split}_{SUBSET}.csv', dtype=str, keep_default_na=False)
        src.append(s[['ID', 'subset', 'input']].rename(columns={'input': 'question'}))
    src = pd.concat(src, ignore_index=True)
    out = src.merge(gt[['ID', 'split', 'question_en']], on='ID', how='left')
    out = out[['ID', 'subset', 'split', 'question', 'question_en']]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding='utf-8')
    n_empty = int((out['question_en'].fillna('').str.len() == 0).sum())
    verbatim = (out['question'].str.strip() == out['question_en'].fillna('').str.strip())
    print(f'\nwrote {OUT}  ({len(out)} rows)')
    print(f'  empty translations      : {n_empty}   (must be 0 before retrieval)')
    print(f'  verbatim (untranslated) : {int(verbatim.sum())} ({100*verbatim.mean():.1f}%)')
    print('  per-split rows:', out.groupby('split').size().to_dict())
    if n_empty:
        print('\nWARNING: empties present — do NOT run retrieval until resolved.')
    else:
        print('\nOK: now run  python run_swahili_bge.py')

if __name__ == '__main__':
    main()

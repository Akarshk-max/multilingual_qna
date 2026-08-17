#!/usr/bin/env python
"""
Swahili CSV -> DOCX for Google Translate document translation.  (mirrors the proven Akan flow)

Each split becomes a .docx holding a 2-column TABLE: [ID | question]. Google Translate preserves the
table and translates each question cell in isolation (adjacent questions can't merge), while the
alphanumeric ID cells pass through untranslated -> we map translations back by ID AND by row order.

After Google returns the translated .docx, run 03_docx_to_csv.py to rebuild ID -> question_en.

Large splits are chunked (<= CHUNK rows/file) so we stay well under Google's per-document limit
(very long docs can be silently truncated). Upload each part to translate.google.com (Documents),
set source = Swahili, target = English, download, and KEEP THE FILENAMES.

Out: swahili_fixes/swahili_docx/*.docx  +  {split}_id_order.csv (alignment fallback)
"""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt

HERE = Path(__file__).resolve().parent
SRC  = HERE / 'swahili_csvs'
OUT  = HERE / 'swahili_docx'
OUT.mkdir(parents=True, exist_ok=True)
SUBSET = 'Swa_Ken'
CHUNK = 1500          # Test/Val fit in one file; Train (2070) splits into 2 parts

def build_docx(df, path):
    doc = Document()
    doc.styles['Normal'].font.size = Pt(10)
    t = doc.add_table(rows=1, cols=2)
    t.style = 'Table Grid'
    h = t.rows[0].cells
    h[0].text = 'ID'; h[1].text = 'question'          # row 0 = header, skipped on parse
    for _id, q in zip(df['ID'], df['input']):
        cells = t.add_row().cells
        cells[0].text = str(_id)
        cells[1].text = str(q)
    doc.save(path)
    return path.stat().st_size

def main():
    manifest = []
    for split in ['Test', 'Val', 'Train']:
        df = pd.read_csv(SRC / f'{split}_{SUBSET}.csv', dtype=str, keep_default_na=False)
        n = len(df)
        parts = [df.iloc[i:i+CHUNK].reset_index(drop=True) for i in range(0, n, CHUNK)]
        for k, part in enumerate(parts, 1):
            name = f'{split}_{SUBSET}.docx' if len(parts) == 1 else f'{split}_{SUBSET}_part{k}of{len(parts)}.docx'
            sz = build_docx(part, OUT / name)
            manifest.append((name, len(part), round(sz/1e6, 2)))
            print(f'{name:34s} {len(part):5d} rows  {sz/1e6:5.2f} MB')
        # order-preservation safety net (parse falls back to this if Google mangles an ID cell)
        df[['ID']].to_csv(OUT / f'{split}_id_order.csv', index=False)
    total = sum(m[1] for m in manifest)
    print(f'\n{len(manifest)} docx file(s), {total} rows total  ->  {OUT}')
    print('id-order manifests written (Test/Val/Train_id_order.csv) for alignment fallback.')

if __name__ == '__main__':
    main()

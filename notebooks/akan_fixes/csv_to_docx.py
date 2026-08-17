#!/usr/bin/env python
"""
Akan CSV -> DOCX for Google Translate document translation.

Each split becomes a .docx holding a 2-column TABLE: [ID | question]. Google Translate preserves the
table and translates each question cell in isolation (adjacent questions can't merge), while the
alphanumeric ID cells pass through untranslated -> we map translations back by ID AND by row order.

After Google returns the translated .docx, run docx_to_csv.py to rebuild ID -> question_en.

Large splits are chunked (<= CHUNK rows/file) so we stay well under Google's per-document length limit
(very long docs can be silently truncated). Upload each part, keep the filenames.
"""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt

SRC = Path(__file__).resolve().parent / 'akan_csvs'
OUT = Path(__file__).resolve().parent / 'akan_docx'
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 1500          # rows per docx; Test/Val fit in one, Train splits into parts

def build_docx(df, path):
    doc = Document()
    # keep the font small/normal; styling doesn't matter to Google, but smaller = lighter file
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
        df = pd.read_csv(SRC / f'{split}_Aka_Gha.csv', dtype=str, keep_default_na=False)
        n = len(df)
        parts = [df.iloc[i:i+CHUNK].reset_index(drop=True) for i in range(0, n, CHUNK)]
        for k, part in enumerate(parts, 1):
            name = f'{split}_Aka_Gha.docx' if len(parts) == 1 else f'{split}_Aka_Gha_part{k}of{len(parts)}.docx'
            sz = build_docx(part, OUT / name)
            manifest.append((name, len(part), round(sz/1e6, 2)))
            print(f'{name:34s} {len(part):5d} rows  {sz/1e6:5.2f} MB')
    # order-preservation safety net: a flat ID order list per split (parse can fall back to this)
    for split in ['Test', 'Val', 'Train']:
        df = pd.read_csv(SRC / f'{split}_Aka_Gha.csv', dtype=str, keep_default_na=False)
        df[['ID']].to_csv(OUT / f'{split}_id_order.csv', index=False)
    total = sum(m[1] for m in manifest)
    print(f'\n{len(manifest)} docx file(s), {total} rows total  ->  {OUT}')
    print('id-order manifests written (Test/Val/Train_id_order.csv) for alignment fallback.')

if __name__ == '__main__':
    main()

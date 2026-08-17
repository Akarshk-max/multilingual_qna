#!/usr/bin/env python
"""Builds nllb-3.3b-translate-aka.ipynb — NLLB-200-3.3B Akan(aka_Latn)->English question translation cache.
Mirrors the Luganda translate flow (which gave LB 0.591092). Run: python build_aka_translate_nb.py"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s})

md("""# NLLB-200-3.3B — Akan(Twi)->English QUESTION translation (retrieval pivot)

Mirrors the Luganda translate-pivot flow that gave **LB 0.591092** (Lug pivot val R1 0.5377->0.6433).
For Akan there is **no downloadable specialist** (GhanaNLP's HF org is fill-mask BERTs only; Khaya is API-only),
so we use **`facebook/nllb-200-3.3B`** (`aka_Latn`->`eng_Latn`) — covers Akan natively, runs on Kaggle.

**Why:** BGE-M3 embeds English far better than Akan (for Luganda, native BGE *lost* to char copy). Translate every
Akan *question* (train+val+test) to English so the within-Akan dense nearest-neighbour match improves; we then copy
the matched row's **native Akan answer** (translation improves the *match*, never the answer).

**Akan is the biggest prize:** 492 test rows (18.8%), live source = char copy at only **R1 0.384 / RL 0.218**.

**Output:** `aka_questions_translated.csv` (ID, subset, split, question, question_en) -> upload as a Kaggle dataset;
NB-A (`multiling_dense_retrieval.ipynb`) reads `question_en` for Aka_Gha. Decoding is **deterministic** (beam=5)
for a reproducible one-time cache. Adoption is val-gated downstream: keep the pivot only if val R1 >= char + 0.005.

**Kaggle setup:** attach Train/Val/Test CSVs; **Internet ON** (downloads NLLB ~7 GB) or attach an offline NLLB
dataset; **GPU ON** (bf16).""")

code("""# ============================================================
# CELL 1: CONFIG
# ============================================================
SUBSET   = 'Aka_Gha'
SRC_LANG = 'aka_Latn'      # NLLB FLORES-200 code for Akan
TGT_LANG = 'eng_Latn'
NLLB_HF  = 'facebook/nllb-200-3.3B'   # used if no offline NLLB dataset is attached

# Deterministic decoding for a reproducible one-time cache.
GEN_KWARGS = dict(num_beams=5, do_sample=False, no_repeat_ngram_size=3,
                  early_stopping=True, max_new_tokens=256)   # Akan questions are long (max ~103 words)
GEN_BATCH_SIZE = 16
MAX_INPUT_LEN  = 512
SMOKE = False              # True -> translate only the first 16 unique questions (quick dry run)

import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Config | translate', SUBSET, SRC_LANG, '->', TGT_LANG,
      '| beams', GEN_KWARGS['num_beams'], 'deterministic | batch', GEN_BATCH_SIZE, '| device', DEVICE)""")

code("""# ============================================================
# CELL 2: SETUP (paths, deps) — NLLB tokenizer needs sentencepiece
# ============================================================
import os, re, unicodedata, warnings, subprocess, sys, glob
from pathlib import Path
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
subprocess.run([sys.executable,'-m','pip','install','-q','sentencepiece'], check=True)

HF_CACHE = Path('/kaggle/working/hf_cache'); HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(HF_CACHE)
OUTPUT_DIR = Path('/kaggle/working/outputs/nllb_aka_translate'); OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def find_file(name):
    hits = sorted(Path('/kaggle/input').glob('**/' + name), key=lambda p: len(p.parts))
    if not hits: raise FileNotFoundError('Cannot find ' + name + ' under /kaggle/input')
    return hits[0]

def find_nllb():
    # offline NLLB dataset (config.json + safetensors under an 'nllb' path); else fall back to HF id
    for cfg in glob.glob('/kaggle/input/**/config.json', recursive=True):
        d = os.path.dirname(cfg)
        if any('nllb' in p.lower() for p in d.split(os.sep)) and glob.glob(d + '/*.safetensors'):
            return d
    print('no offline NLLB dataset found -> downloading from HF (internet ON required)')
    return NLLB_HF

TRAIN_CSV = find_file('Train.csv'); VAL_CSV = find_file('Val.csv'); TEST_CSV = find_file('Test.csv')
print('Output:', OUTPUT_DIR); print('Train :', TRAIN_CSV); print('Val   :', VAL_CSV); print('Test  :', TEST_CSV)""")

code("""# ============================================================
# CELL 3: LOAD QUESTIONS (Aka_Gha across train+val+test), clean, dedup
# ============================================================
import pandas as pd
_WS = re.compile(r'\\s+'); _HTML = re.compile(r'&nbsp;|&amp;|&lt;|&gt;'); _BR = re.compile(r'<br\\s*/?>|<p>|</p>')
def clean_text(t):
    if not isinstance(t, str): return ''
    t = unicodedata.normalize('NFC', t); t = _HTML.sub(' ', t); t = _BR.sub(' ', t)   # NFC keeps the special chars
    return _WS.sub(' ', t).strip()

def load_split(csv_path, split):
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    q_col = next((c for c in ['input','question','Question','Input'] if c in df.columns), None)
    out = pd.DataFrame({'ID': df['ID'].astype(str),
                        'subset': df['subset'].map(clean_text) if 'subset' in df.columns else 'unknown',
                        'split': split, 'question': df[q_col].map(clean_text)})
    return out[out['subset'] == SUBSET].reset_index(drop=True)

frames = [load_split(TRAIN_CSV,'train'), load_split(VAL_CSV,'val'), load_split(TEST_CSV,'test')]
rows = pd.concat(frames, ignore_index=True)
rows = rows[rows['question'].str.len() > 0].reset_index(drop=True)
uniq = sorted(rows['question'].unique().tolist())
if SMOKE: uniq = uniq[:16]
print('Aka_Gha rows: train', len(frames[0]), 'val', len(frames[1]), 'test', len(frames[2]),
      '| total', len(rows), '| unique questions to translate', len(uniq))
print('Sample Akan question:\\n ', uniq[0][:200])""")

code("""# ============================================================
# CELL 4: LOAD NLLB-200-3.3B (bf16) + tokenizer
# ============================================================
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
NLLB_PATH = find_nllb()
print('loading NLLB from', NLLB_PATH, '| bf16', BF16)
tok = AutoTokenizer.from_pretrained(NLLB_PATH, src_lang=SRC_LANG)
model = AutoModelForSeq2SeqLM.from_pretrained(
    NLLB_PATH, torch_dtype=torch.bfloat16 if BF16 else torch.float32,
    device_map={'': 0} if DEVICE == 'cuda' else None)
model.eval()

def tgt_id():
    try: return tok.convert_tokens_to_ids(TGT_LANG)
    except Exception: return tok.lang_code_to_id[TGT_LANG]
FORCED_BOS = tgt_id()
print('vocab', len(tok), '| src_lang', tok.src_lang, '| forced_bos', FORCED_BOS,
      '| params', round(model.num_parameters()/1e9, 2), 'B')""")

code("""# ============================================================
# CELL 5: TRANSLATE FN + SANITY CHECK
# ============================================================
from tqdm.auto import tqdm
@torch.no_grad()
def translate(texts):
    tok.src_lang = SRC_LANG
    out = []
    for i in tqdm(range(0, len(texts), GEN_BATCH_SIZE), desc='translate'):
        chunk = texts[i:i+GEN_BATCH_SIZE]
        enc = tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=MAX_INPUT_LEN)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen = model.generate(**enc, forced_bos_token_id=FORCED_BOS, **GEN_KWARGS)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out

for src, en in zip(uniq[:3], translate(uniq[:3])):
    print('\\nAKA:', src[:170]); print('EN :', en[:170])""")

code("""# ============================================================
# CELL 6: TRANSLATE ALL UNIQUE QUESTIONS -> map back -> save cache CSV
# ============================================================
en_uniq = translate(uniq)
aka2en = dict(zip(uniq, en_uniq))
rows_out = rows.copy()
rows_out['question_en'] = rows_out['question'].map(lambda q: aka2en.get(q, ''))
if SMOKE: rows_out = rows_out[rows_out['question'].isin(set(uniq))].reset_index(drop=True)

n_empty = int((rows_out['question_en'].str.len() == 0).sum())
out_csv = OUTPUT_DIR / 'aka_questions_translated.csv'
rows_out.to_csv(out_csv, index=False)
print('Saved', len(rows_out), 'rows ->', out_csv)
print('unique translated', len(en_uniq), '| empty translations', n_empty)
print(rows_out[['split','question','question_en']].head(6).to_string(index=False))""")

code("""# ============================================================
# CELL 7: VERIFY — counts per split, length sanity, no empties
# ============================================================
g = rows_out.groupby('split').size()
print('rows per split:\\n', g.to_string())
wl_aka = rows_out['question'].str.split().map(len); wl_en = rows_out['question_en'].str.split().map(len)
print('\\nwords/question  AKA median', int(wl_aka.median()), ' EN median', int(wl_en.median()))
assert (rows_out['question_en'].str.len() > 0).all(), 'EMPTY translations present — investigate before upload'
print('\\nAll questions translated. Upload aka_questions_translated.csv as a Kaggle dataset, then run NB-A')
print('with SUBSETS=[\\'Aka_Gha\\'] and the Aka_Gha entry already in TRANSLATION_CACHES.')""")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = Path(__file__).resolve().parent / "nllb-3.3b-translate-aka.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, "(" + str(len(cells)), "cells)")

#!/usr/bin/env python
"""
Generate notebooks/eng_gha_mbr_generation.ipynb (Eng_Gha generation rebuild).

Reuses, VERBATIM, the working MBR notebook's offline-load (CELL 5), dataset build (CELL 4),
and ROUGE/MBR utilities (CELL 6) so model behaviour is identical. Adds:
  - PF-1-corrected length-released decode params (kill the mT5-era min_new_tokens floor)
  - a 3-arm comparison on ONE seeded 300-row Eng_Gha val slice: baseline / G1 length-fix / G2 MBR
  - winner -> full 491-row Eng_Gha test generation -> eng_gha_test_predictions.csv

Run locally: python notebooks/build_eng_gha_mbr_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC  = ROOT / 'lora-reoading-and-mbr.ipynb'
OUT  = ROOT / 'eng_gha_mbr_generation.ipynb'

src = json.loads(SRC.read_text(encoding='utf-8'))
scode = [''.join(c.get('source', [])) for c in src['cells'] if c.get('cell_type') == 'code']
CELL_SETUP, CELL_DATA, CELL_LOAD, CELL_UTIL = scode[1], scode[4], scode[5], scode[6]

# --- patch CELL_UTIL: add 'r1rl' utility + beam/MBR-on-rows/reporting helpers ---
assert 'return s[metric].fmeasure' in CELL_UTIL
CELL_UTIL = CELL_UTIL.replace(
    "    return s[metric].fmeasure",
    "    if metric == 'r1rl':\n"
    "        return (s['rouge1'].fmeasure + s['rougeL'].fmeasure) / 2\n"
    "    return s[metric].fmeasure", 1)

# --- patch CELL_LOAD: auto-discover the adapter (avoid the FAILED RAFT adapter) ---
_OLD_ADAPTER_BLOCK = """# ---- Verify adapter path ------------------------------------------
_adapter_p = Path(ADAPTER_PATH)
if not _adapter_p.is_dir():
    raise FileNotFoundError(
        f'Adapter not found at {ADAPTER_PATH}\\n'
        f'Check that notebook "{PREV_NB_SLUG}" is attached as an input and has been run.\\n'
        f'/kaggle/input contents: {sorted(str(d) for d in Path("/kaggle/input").iterdir())}')
if not (_adapter_p / 'adapter_config.json').exists():
    raise FileNotFoundError(
        f'adapter_config.json missing in {ADAPTER_PATH} — directory may be incomplete.')
print(f'Adapter : {ADAPTER_PATH}  [OK]')"""

_NEW_ADAPTER_BLOCK = """# ---- Resolve adapter path: auto-discover, AVOID the failed RAFT adapter ----
# We need the BASE AfriqueQwen-14B run-2 adapter (behind the 0.4567/0.2767 Eng_Gha bar),
# NOT 'aq14b_english_raft' (the RAFT run we already know underperforms).
_adapter_p = Path(ADAPTER_PATH)
if not (_adapter_p / 'adapter_config.json').exists():
    print(f'Configured ADAPTER_PATH invalid ({ADAPTER_PATH}); searching /kaggle/input ...')
    _hits = sorted({p.parent for p in Path('/kaggle/input').rglob('adapter_config.json')},
                   key=lambda d: len(str(d)))
    if not _hits:
        raise FileNotFoundError(
            'No adapter_config.json anywhere under /kaggle/input. Attach the AfriqueQwen-14B '
            'LoRA-adapter notebook (the run-2 / afriquequen_r32 output).\\n'
            f'/kaggle/input: {sorted(str(d) for d in Path("/kaggle/input").iterdir())}')
    print(f'Found {len(_hits)} adapter(s):')
    for d in _hits:
        print('   ', d)
    def _adapter_score(d):
        s = str(d).lower()
        return (-100 if 'raft' in s else 0) + (10 if 'afriquequen' in s else 0) \\
             + (5 if 'r32' in s else 0) + (3 if 'aq14b' in s else 0)
    _ranked = sorted(_hits, key=_adapter_score, reverse=True)
    _adapter_p = _ranked[0]
    if 'raft' in str(_adapter_p).lower():
        raise FileNotFoundError(
            f'Only RAFT adapter(s) found (best={_adapter_p}). RAFT is the FAILED Eng_Gha run.\\n'
            'Attach the BASE AfriqueQwen-14B run-2 adapter (afriquequen_r32) and re-run.')
    ADAPTER_PATH = str(_adapter_p)
print(f'Adapter : {ADAPTER_PATH}  [OK]  (chosen as non-RAFT AQ14B adapter)')"""

assert _OLD_ADAPTER_BLOCK in CELL_LOAD, 'adapter block not found verbatim in CELL_LOAD'
CELL_LOAD = CELL_LOAD.replace(_OLD_ADAPTER_BLOCK, _NEW_ADAPTER_BLOCK, 1)

# --- patch CELL_LOAD: robust tokenizer resolution (adapter dir lacks merges.txt/tokenizer.json) ---
_OLD_TOK = "tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, use_fast=True, local_files_only=True)"
_NEW_TOK = (
    "# A Qwen/BPE tokenizer needs tokenizer.json OR (vocab.json + merges.txt).\n"
    "# The uploaded adapter dir may have only vocab.json -> search adapter, base model, then all inputs.\n"
    "def _usable_tok(d):\n"
    "    d = Path(d)\n"
    "    return (d / 'tokenizer.json').exists() or ((d / 'vocab.json').exists() and (d / 'merges.txt').exists())\n"
    "_tok_cands = [ADAPTER_PATH, LOCAL_MODEL_PATH]\n"
    "_tok_cands += [str(p.parent) for p in Path('/kaggle/input').rglob('tokenizer.json')]\n"
    "_tok_cands += [str(p.parent) for p in Path('/kaggle/input').rglob('merges.txt')]\n"
    "_tok_src = next((c for c in dict.fromkeys(_tok_cands) if _usable_tok(c)), None)\n"
    "if _tok_src is None:\n"
    "    raise FileNotFoundError(\n"
    "        'No complete tokenizer found (need tokenizer.json, or vocab.json + merges.txt). '\n"
    "        'Your adapter dir has vocab.json but not merges.txt/tokenizer.json. '\n"
    "        'Add tokenizer.json to the adapter dataset (from the AfriqueQwen-14B base download), '\n"
    "        'or attach the base model tokenizer.')\n"
    "print(f'Tokenizer source: {_tok_src}')\n"
    "tokenizer = AutoTokenizer.from_pretrained(_tok_src, use_fast=True, local_files_only=True)"
)
assert _OLD_TOK in CELL_LOAD, 'tokenizer line not found in CELL_LOAD'
CELL_LOAD = CELL_LOAD.replace(_OLD_TOK, _NEW_TOK, 1)

EXTRA_UTIL = r'''

# ============================================================
# Eng_Gha experiment helpers (beam decode for G1/baseline; row-list runners)
# ============================================================
@torch.no_grad()
def beam_decode_batch(prompts, gen_kwargs):
    """Single beam-search decode (do_sample=False) so length_penalty/num_beams apply."""
    tokenizer.padding_side = 'left'
    enc = tokenizer(prompts, return_tensors='pt', padding=True,
                    truncation=True, max_length=MAX_SEQ_LEN).to(DEVICE)
    plen = enc.input_ids.shape[1]
    out = model.generate(
        input_ids      = enc.input_ids,
        attention_mask = enc.attention_mask,
        do_sample      = False,
        pad_token_id   = tokenizer.pad_token_id,
        eos_token_id   = tokenizer.eos_token_id,
        **gen_kwargs)
    texts = tokenizer.batch_decode(out[:, plen:], skip_special_tokens=True)
    tokenizer.padding_side = 'right'
    return [postprocess(t) for t in texts]

def run_beam_on_rows(rows, gen_kwargs, batch_size=24, desc='beam'):
    preds = [None] * len(rows)
    for j in tqdm(range(0, len(rows), batch_size), desc=desc):
        chunk   = list(range(j, min(j + batch_size, len(rows))))
        prompts = [make_prompt(rows[m]['question'], rows[m]['subset']) for m in chunk]
        for m, o in zip(chunk, beam_decode_batch(prompts, gen_kwargs)):
            preds[m] = o
    return preds

def run_mbr_on_rows(rows, batch_size=MBR_BATCH_SIZE, desc='MBR'):
    preds = [None] * len(rows); allc = [None] * len(rows)
    for j in tqdm(range(0, len(rows), batch_size), desc=desc):
        chunk   = list(range(j, min(j + batch_size, len(rows))))
        prompts = [make_prompt(rows[m]['question'], rows[m]['subset']) for m in chunk]
        bests, cands = mbr_decode_batch(prompts, subset=SUBSET)
        for m, b, c in zip(chunk, bests, cands):
            preds[m] = b; allc[m] = c
    return preds, allc

def wlen_stats(texts):
    w = np.array([len(t.split()) for t in texts])
    return {'p10': int(np.percentile(w, 10)), 'p50': int(np.percentile(w, 50)),
            'p90': int(np.percentile(w, 90)), 'mean': round(float(w.mean()), 1)}

def report_rows(preds, rows, tag):
    refs = [r['answer'] for r in rows]
    r1 = float(np.mean([rouge_score_pair(p, r, 'rouge1', _rs_official) for p, r in zip(preds, refs)]))
    rl = float(np.mean([rouge_score_pair(p, r, 'rougeL', _rs_official) for p, r in zip(preds, refs)]))
    print(f'{tag:14s} R1 {r1:.4f}  RL {rl:.4f}  | dR1 {r1-BASELINE_R1:+.4f}  dRL {rl-BASELINE_RL:+.4f}  | len {wlen_stats(preds)}')
    return r1, rl
'''
CELL_UTIL = CELL_UTIL + EXTRA_UTIL

# ---------------------------------------------------------------------------
CONFIG = r'''# ============================================================
# CELL 1: CONFIG  — Eng_Gha generation rebuild (MBR decoding + PF-1 length fix)
# ============================================================
# Attachments needed:
#   - YOUR uploaded run-2 adapter dataset (the afriquequen_r32 / FAQLM LoRA output) -> set ADAPTER_PATH below
#   - dataset 'part-2-data'   (AfriqueQwen-14B-part1 shards)
#   - dataset 'afriquelm-model' (AfriqueQwen-14B-part2 shards)
#   - the competition CSVs (Train.csv / Val.csv / Test.csv) somewhere under /kaggle/input
#
# >>> EDIT THIS to your uploaded adapter dataset, e.g. '/kaggle/input/aq14b-r32-adapter/lora_adapter'.
#     If wrong/blank, the load cell AUTO-DISCOVERS any adapter_config.json under /kaggle/input
#     (and refuses the RAFT adapter), so the worst case just prints what it found.
ADAPTER_PATH = '/kaggle/input/aq14b-r32-adapter/lora_adapter'
PREV_NB_SLUG = 'aq14b-r32-adapter'

# Force a clean rebuild from CSVs (don't depend on run-2's tokenised cache schema):
DATA_DIR_INPUT = '/kaggle/input/__force_rebuild_from_csv__'
DATA_DIR_WORK  = '/kaggle/working/processed_data_engcha'

PART1_DATASET_SLUG = 'part-2-data';     PART1_FOLDER = 'AfriqueQwen-14B-part1'
PART2_DATASET_SLUG = 'afriquelm-model'; PART2_FOLDER = 'AfriqueQwen-14B-part2'

TRAIN_CSV_NAME = 'Train.csv'; VAL_CSV_NAME = 'Val.csv'; TEST_CSV_NAME = 'Test.csv'

# ---- SCOPE: Eng_Gha only -------------------------------------------
SUBSET        = 'Eng_Gha'
TRAIN_SUBSETS = [SUBSET]
VAL_SUBSETS   = [SUBSET]
MAX_SEQ_LEN   = 512

# ---- Baseline bar to beat (current LB source = AQ14B run-1 gens) ----
BASELINE_R1 = 0.4567
BASELINE_RL = 0.2767
ADOPT_RL    = 0.01     # adopt an arm iff val RL >= BASELINE_RL + 0.01 and R1 not below baseline-0.005

# ---- Eval slice / test ---------------------------------------------
N_VAL_SLICE    = 300   # seeded Eng_Gha val slice — SAME rows for all three arms
VAL_SLICE_SEED = 42
N_TEST         = 491

# ---- Decode configs (all three on the SAME slice) ------------------
# A0 baseline: reproduces the live LB source's over-generation (mT5-era floor + lp>1).
GEN_KWARGS_BASELINE = dict(num_beams=4, length_penalty=1.2, no_repeat_ngram_size=3,
                           repetition_penalty=1.15, early_stopping=False,
                           max_new_tokens=256, min_new_tokens=80)
# G1 length-released (PF-1): kill the floor (80->8), push shorter (lp 1.2->0.75),
# keep max generous (240 ~= p99 ref) so genuinely long answers aren't truncated.
GEN_KWARGS_G1 = dict(num_beams=4, length_penalty=0.75, no_repeat_ngram_size=3,
                     repetition_penalty=1.15, early_stopping=True,
                     max_new_tokens=240, min_new_tokens=8)

# G2 MBR decoding (over length-released SAMPLES). length_penalty/num_beams are
# stripped automatically in sampling mode (see _MBR_SAMPLE_KEYS).
MBR_K           = 8
MBR_TEMPERATURE = 0.85
MBR_TOP_P       = 0.92
MBR_BATCH_SIZE  = 60
MBR_UTILITY     = 'r1rl'    # pick the candidate maximising consensus on (R1+RL)/2 -> ONE rule-compliant answer
_MBR_SAMPLE_KEYS = {'min_new_tokens', 'max_new_tokens', 'no_repeat_ngram_size'}
_SUBSET_GEN_KWARGS = {SUBSET: dict(no_repeat_ngram_size=3, max_new_tokens=240, min_new_tokens=8)}
_DEFAULT_GEN_KWARGS = dict(no_repeat_ngram_size=3, max_new_tokens=240, min_new_tokens=8)

SMOKE    = False
EXP_NAME = 'eng_gha_mbr'

import os as _os
NUM_WORKERS = min(8, (_os.cpu_count() or 4))
print(f'Config | subset={SUBSET} | baseline R1 {BASELINE_R1} / RL {BASELINE_RL}')
print(f'Slice  | {N_VAL_SLICE} val rows (seed {VAL_SLICE_SEED}) | test {N_TEST}')
print(f'MBR    | K={MBR_K} temp={MBR_TEMPERATURE} top_p={MBR_TOP_P} utility={MBR_UTILITY}')
'''

IMPORTS = r'''# ============================================================
# CELL 1b: core imports
# ============================================================
import torch, numpy as np, pandas as pd
print('torch', torch.__version__, '| cuda', torch.cuda.is_available())
'''

SLICE = r'''# ============================================================
# CELL 7: build the seeded Eng_Gha val slice (SAME rows for every arm)
# ============================================================
_v = dsets['validation']
val_all = [{'id': i, 'question': q, 'answer': a, 'subset': s}
           for i, q, a, s in zip(_v['id'], _v['question'], _v['answer'], _v['subset'])
           if s == SUBSET]
rng = np.random.RandomState(VAL_SLICE_SEED)
sel = rng.permutation(len(val_all))[:N_VAL_SLICE]
val_slice = [val_all[k] for k in sel]
ref_w = wlen_stats([r['answer'] for r in val_slice])
print(f'Eng_Gha val total {len(val_all)} -> slice {len(val_slice)} | reference len {ref_w}')
'''

ARM_A0 = r'''# ============================================================
# CELL 8: ARM A0 — BASELINE decode (reproduces the live LB source on this slice)
# ============================================================
model.eval()
preds_base = run_beam_on_rows(val_slice, GEN_KWARGS_BASELINE, desc='A0 baseline')
r1_0, rl_0 = report_rows(preds_base, val_slice, 'A0 baseline')
print(f'(sanity: should land near the LB source {BASELINE_R1:.4f}/{BASELINE_RL:.4f}; slice noise ~0.01-0.02)')
'''

ARM_G1 = r'''# ============================================================
# CELL 9: ARM G1 — length-released beam decode (PF-1 fix; kill the floor)
# ============================================================
preds_g1 = run_beam_on_rows(val_slice, GEN_KWARGS_G1, desc='G1 lenfix')
r1_1, rl_1 = report_rows(preds_g1, val_slice, 'G1 lenfix')
'''

ARM_G2 = r'''# ============================================================
# CELL 10: ARM G2 — MBR decoding over length-released samples (K=8, r1rl consensus)
# ============================================================
preds_g2, cands_g2 = run_mbr_on_rows(val_slice, desc='G2 MBR')
r1_2, rl_2 = report_rows(preds_g2, val_slice, 'G2 MBR')
'''

DECIDE = r'''# ============================================================
# CELL 11: compare arms + pick winner (pre-registered adoption rule)
# ============================================================
arms = {
    'baseline':  dict(r1=r1_0, rl=rl_0, kind='beam', kw=GEN_KWARGS_BASELINE, preds=preds_base),
    'G1_lenfix': dict(r1=r1_1, rl=rl_1, kind='beam', kw=GEN_KWARGS_G1,       preds=preds_g1),
    'G2_mbr':    dict(r1=r1_2, rl=rl_2, kind='mbr',  kw=None,                preds=preds_g2),
}
print(f'{"arm":12s} {"R1":>7s} {"RL":>7s}  {"dRL_vs_base":>11s}')
for n, a in arms.items():
    print(f'{n:12s} {a["r1"]:7.4f} {a["rl"]:7.4f}  {a["rl"]-BASELINE_RL:+11.4f}')

# adoption: beat BASELINE_RL by +ADOPT_RL with no meaningful R1 regression
elig = [n for n, a in arms.items() if n != 'baseline'
        and a['rl'] >= BASELINE_RL + ADOPT_RL and a['r1'] >= BASELINE_R1 - 0.005]
winner = max(elig, key=lambda n: arms[n]['rl']) if elig else 'baseline'
print(f'\nELIGIBLE: {elig or "none"}  ->  WINNER: {winner}')
if winner == 'baseline':
    print('No arm cleared the bar — DO NOT submit; keep the 0.64484 file. Re-read 20 gens for autopsy.')

# save val-slice predictions for all arms (autopsy)
pd.DataFrame({
    'id':        [r['id'] for r in val_slice],
    'reference': [r['answer'] for r in val_slice],
    'baseline':  preds_base, 'G1_lenfix': preds_g1, 'G2_mbr': preds_g2,
}).to_csv(OUTPUT_DIR / 'eng_gha_val_slice_arms.csv', index=False)
print(f'Saved -> {OUTPUT_DIR}/eng_gha_val_slice_arms.csv')
'''

TEST = r'''# ============================================================
# CELL 12: run WINNER on full Eng_Gha test (491) -> predictions CSV
# ============================================================
_t = dsets['test']
test_rows = [{'id': i, 'question': q, 'answer': '', 'subset': s}
             for i, q, s in zip(_t['id'], _t['question'], _t['subset']) if s == SUBSET]
print(f'Eng_Gha test rows: {len(test_rows)} (expect {N_TEST})')
assert len(test_rows) == N_TEST, 'Eng_Gha test count mismatch — check Test.csv'

if winner == 'G2_mbr':
    preds_test, _ = run_mbr_on_rows(test_rows, desc='TEST MBR')
elif winner == 'G1_lenfix':
    preds_test = run_beam_on_rows(test_rows, GEN_KWARGS_G1, desc='TEST G1')
else:
    preds_test = run_beam_on_rows(test_rows, GEN_KWARGS_BASELINE, desc='TEST baseline')

out_test = pd.DataFrame({'ID': [r['id'] for r in test_rows], 'prediction': preds_test})
out_test.to_csv(OUTPUT_DIR / 'eng_gha_test_predictions.csv', index=False)
print(f'len stats (test gens): {wlen_stats(preds_test)}')
print(f'WINNER = {winner}  ->  saved {OUTPUT_DIR}/eng_gha_test_predictions.csv')
print('Next (local CPU): swap these 491 Eng_Gha answers into ALL 3 columns of the 0.64484 best, audit, submit.')
'''

INTRO_MD = (
    "# Eng_Gha Generation Rebuild — MBR decoding + PF-1 length fix\n\n"
    "Scope: **Eng_Gha only** (the one English subset retrieval can't beat — model 0.4567/0.2767 > "
    "dense oracle@3 0.419). Plan: `docs/current_plan.md` (2026-06-20).\n\n"
    "**Diagnosis (PF-1):** the model floors at ~66 words (mT5-era `min_new_tokens` + `length_penalty` 1.2) "
    "while references go down to 38 words → it pads short-reference rows, sparing R1 but wrecking RougeL "
    "(0.457 vs 0.277).\n\n"
    "**Three arms on ONE seeded 300-row val slice** (clean attribution): "
    "`A0 baseline` (reproduces the live source) · `G1 lenfix` (release the floor: min 80→8, lp 1.2→0.75) · "
    "`G2 MBR` (K=8 sampled, (R1+RL)/2 consensus). Winner → full 491-row test.\n\n"
    "Reuses the offline-load / dataset-build / ROUGE+MBR utilities **verbatim** from "
    "`lora-reoading-and-mbr.ipynb`. Same Kaggle attachments.\n"
)
BUILD_MD = (
    "## After this notebook (local CPU)\n"
    "Take `eng_gha_test_predictions.csv` and set **all 3 Target columns = the prediction** for the 491 "
    "Eng_Gha rows in `submission_swa_identical_on_619.csv` (the 0.64484 best). Every non-Eng_Gha row stays "
    "byte-identical. Audit (2618 rows, all-3-cols-identical, only 491 changed), then submit."
)

def md(t):   return {'cell_type': 'markdown', 'metadata': {}, 'source': t.splitlines(keepends=True)}
def code(t): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                     'source': t.splitlines(keepends=True)}

cells = [
    md(INTRO_MD),
    code(CONFIG), code(IMPORTS), code(CELL_SETUP), code(CELL_DATA), code(CELL_LOAD), code(CELL_UTIL),
    code(SLICE), code(ARM_A0), code(ARM_G1), code(ARM_G2), code(DECIDE), code(TEST),
    md(BUILD_MD),
]
nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
print(f'wrote {OUT}  ({len(cells)} cells)')

#!/usr/bin/env python
"""
Swahili (Swa_Ken) dense retrieval — NATIVE vs TRANSLATION-PIVOT BGE-M3, A/B'd against char copy.

Ports the LB-proven Stage-1 dense engine (BGE-M3, within-subset, brute-force cosine, corpus = Train UNION
Val, leave-self-out) to Swahili and runs BOTH question representations:
  - NATIVE : embed the original Swahili questions.
  - PIVOT  : embed the Google-translated ENGLISH questions (swa_questions_translated_gt.csv) — BGE-M3 is
             far stronger in English space (for Luganda, native BGE LOST to char; only the pivot won).
In every case the COPIED ANSWER is the neighbour's NATIVE Swahili answer (translation improves the *match*,
never the answer — the reference is Swahili, so ROUGE needs Swahili tokens).

Char top-1 copy is the live board source for Swahili and the bar to beat: val R1 0.6085 / RL 0.5648
(the highest char-copy of any subset — so dense is a real but uncertain bet here).

Adoption (val-gated, per variant): a dense variant is adoptable iff its val R1 >= char_R1 + 0.005.
Chosen = best adoptable variant; if neither clears the bar, char stays (do NOT submit).

Run (GPU recommended; CPU works, slower):
    python run_swahili_bge.py
Outputs (under ./outputs/, bring back for the local submission build):
    neighbors_{train,val,test}.csv   top-10 neighbours of the CHOSEN variant (+ a 'variant' column)
    swa_val_results.csv              char / native / pivot top-1 copy R1/RL + oracle@3
    decisions.json                   chosen_variant + per-variant numbers (same shape as akan_fixes)
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

HERE   = Path(__file__).resolve().parent
SRC    = HERE / 'swahili_csvs'
GT_CSV = HERE / 'outputs' / 'swa_questions_translated_gt.csv'
OUT    = HERE / 'outputs'; OUT.mkdir(parents=True, exist_ok=True)

SUBSET = 'Swa_Ken'
DENSE_MODEL    = 'BAAI/bge-m3'
TOPK           = 10
ADOPT_MIN_GAIN = 0.005
# live char-copy bar (Stage-0, the current board source for Swahili)
CHAR_BAR = {'R1': 0.6085, 'RL': 0.5648}

SCORER = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def score_pair(ref, hyp):
    if not ref or not hyp: return 0.0, 0.0
    s = SCORER.score(ref, hyp); return s['rouge1'].fmeasure, s['rougeL'].fmeasure


def main():
    import torch
    from sentence_transformers import SentenceTransformer
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f'device={DEV}  (BGE-M3 downloads from HF on first run — needs internet)')
    model = SentenceTransformer(DENSE_MODEL, device=DEV)
    model.max_seq_length = 512
    def encode(texts):
        return model.encode(list(texts), batch_size=64 if DEV == 'cuda' else 16,
                            normalize_embeddings=True, show_progress_bar=True).astype(np.float32)

    tr = pd.read_csv(SRC / f'Train_{SUBSET}.csv', dtype=str, keep_default_na=False)
    va = pd.read_csv(SRC / f'Val_{SUBSET}.csv',   dtype=str, keep_default_na=False)
    te = pd.read_csv(SRC / f'Test_{SUBSET}.csv',  dtype=str, keep_default_na=False)
    n_tr, n_va, n_te = len(tr), len(va), len(te)
    log(f'{SUBSET}: train {n_tr} | val {n_va} | test {n_te}')

    corpus_ids = pd.concat([tr['ID'], va['ID']], ignore_index=True).tolist()
    corpus_ans = pd.concat([tr['output'], va['output']], ignore_index=True).astype(str).tolist()
    corpus_q_native = pd.concat([tr['input'], va['input']], ignore_index=True).astype(str).tolist()
    test_q_native   = te['input'].astype(str).tolist()
    val_refs = va['output'].astype(str).tolist()

    # ---- assemble the question text for each variant ----
    variants = {'native': {'corpus': corpus_q_native, 'test': test_q_native}}
    if GT_CSV.exists():
        gt = pd.read_csv(GT_CSV, dtype=str, keep_default_na=False)
        en = gt.set_index('ID')['question_en'].to_dict()
        miss = [i for i in corpus_ids + te['ID'].tolist() if not en.get(i, '').strip()]
        if miss:
            log(f'WARNING: {len(miss)} ids have no/empty translation -> SKIPPING pivot variant. '
                f'Fix swa_questions_translated_gt.csv and rerun.')
        else:
            variants['pivot'] = {'corpus': [en[i] for i in corpus_ids],
                                 'test':   [en[i] for i in te['ID'].tolist()]}
            log('pivot variant ENABLED (translated English questions found).')
    else:
        log(f'no {GT_CSV.name} -> running NATIVE + CHAR only (translate the docx first to enable pivot).')

    # ---- char TF-IDF baseline over NATIVE questions (same as the live board source) ----
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2)
    Xc = cv.fit_transform(corpus_q_native)
    Hva = cosine_similarity(cv.transform(va['input'].astype(str)), Xc).astype(np.float32)
    for i in range(n_va):
        Hva[i, n_tr + i] = -np.inf                       # leave-self-out
    char_top1 = np.argmax(Hva, axis=1)
    r1c = rlc = 0.0
    for i in range(n_va):
        p = score_pair(val_refs[i], corpus_ans[char_top1[i]]); r1c += p[0]; rlc += p[1]
    char_eval = {'R1': r1c / n_va, 'RL': rlc / n_va}
    log(f"char  (recomputed): R1 {char_eval['R1']:.4f}  RL {char_eval['RL']:.4f}   "
        f"(live board bar R1 {CHAR_BAR['R1']:.4f})")

    # ---- each dense variant: encode, leave-self-out val eval, dump top-K neighbours ----
    results = {}
    neigh = {}     # variant -> list of neighbour rows (train/val/test)
    for name, qv in variants.items():
        t0 = time.time()
        C = encode(qv['corpus'])                          # (n_corpus, d)
        T = encode(qv['test']) if n_te else np.zeros((0, C.shape[1]), np.float32)
        log(f'{name}: encoded corpus {len(corpus_ids)} + test {n_te} in {time.time()-t0:.0f}s')

        def dump(split, q_emb, q_ids, self_offset):
            D = (q_emb @ C.T).astype(np.float32)
            # char_sim feature is always computed over the NATIVE text of the query rows
            q_native = (corpus_q_native[self_offset:self_offset + len(q_ids)]
                        if self_offset is not None else test_q_native)
            Hc = cosine_similarity(cv.transform(q_native), Xc).astype(np.float32)
            if self_offset is not None:
                for i in range(len(q_ids)):
                    D[i, self_offset + i] = -np.inf
            top = np.argsort(-D, axis=1)[:, :TOPK]
            rows = []
            for i in range(len(q_ids)):
                for rank, dcol in enumerate(top[i]):
                    rows.append({'split': split, 'subset': SUBSET, 'query_ID': q_ids[i], 'rank': rank,
                                 'neighbor_ID': corpus_ids[dcol], 'score': float(D[i, dcol]),
                                 'dense_sim': float(D[i, dcol]), 'char_sim': float(Hc[i, dcol]),
                                 'variant': name})
            return rows, top

        tr_rows, _      = dump('train', C[:n_tr], tr['ID'].tolist(), 0)
        va_rows, top_va = dump('val',   C[n_tr:], va['ID'].tolist(), n_tr)
        te_rows         = dump('test',  T, te['ID'].tolist(), None)[0] if n_te else []
        neigh[name] = tr_rows + va_rows + te_rows

        r1d = rld = o3 = 0.0
        for i in range(n_va):
            p = score_pair(val_refs[i], corpus_ans[top_va[i, 0]]); r1d += p[0]; rld += p[1]
            o3 += max(score_pair(val_refs[i], corpus_ans[top_va[i, k]])[0] for k in range(3))
        results[name] = {'R1': r1d / n_va, 'RL': rld / n_va, 'oracle3_R1': o3 / n_va}
        log(f"{name}: dense R1 {results[name]['R1']:.4f}  RL {results[name]['RL']:.4f}  "
            f"oracle@3 {results[name]['oracle3_R1']:.4f}")
        del C, T

    # ---- decide ----
    print('\n=== Swa_Ken val top-1 copy (corpus = train UNION val, leave-self-out) ===')
    print(f"  char            : R1 {char_eval['R1']:.4f}  RL {char_eval['RL']:.4f}")
    for name in ('native', 'pivot'):
        if name in results:
            e = results[name]
            print(f"  dense {name:7s}: R1 {e['R1']:.4f}  RL {e['RL']:.4f}  oracle@3 {e['oracle3_R1']:.4f}  "
                  f"(gain over char R1 {e['R1']-char_eval['R1']:+.4f})")
    adoptable = {n: e for n, e in results.items() if e['R1'] >= char_eval['R1'] + ADOPT_MIN_GAIN}
    if adoptable:
        chosen = max(adoptable, key=lambda n: adoptable[n]['R1'])
        source = 'dense'
        print(f"\nCHOSEN: dense '{chosen}'  (clears char + {ADOPT_MIN_GAIN}).")
    else:
        chosen = 'char'; source = 'char'
        print(f"\nCHOSEN: char (neither dense variant clears char + {ADOPT_MIN_GAIN}). "
              f"Do NOT submit a dense swap for Swahili — char copy stays live.")

    # ---- write neighbours for the chosen dense variant (if any) + results + decision ----
    if chosen in neigh:
        nb = pd.DataFrame(neigh[chosen])
        for split in ['train', 'val', 'test']:
            sl = nb[nb.split == split]
            sl.to_csv(OUT / f'neighbors_{split}.csv', index=False)
            log(f'neighbors_{split}.csv: {len(sl)} rows (variant={chosen})')
    else:
        log('no dense variant chosen -> neighbors_*.csv NOT written (nothing to swap).')

    pd.DataFrame([{'variant': 'char', **char_eval}] +
                 [{'variant': n, **e} for n, e in results.items()]).to_csv(
                 OUT / 'swa_val_results.csv', index=False)
    decision = {
        'subsets': {SUBSET: {
            'char_R1': round(char_eval['R1'], 4), 'char_RL': round(char_eval['RL'], 4),
            'dense_native_R1': round(results.get('native', {}).get('R1', 0.0), 4),
            'dense_pivot_R1':  round(results.get('pivot',  {}).get('R1', 0.0), 4),
            'chosen_variant': chosen, 'source': source,
            'dense_gain_over_char': round(results.get(chosen, {}).get('R1', char_eval['R1']) - char_eval['R1'], 4)
            if chosen != 'char' else 0.0,
        }},
        'adopt_min_gain': ADOPT_MIN_GAIN, 'adopt_max_drop': 0.01,
    }
    with open(OUT / 'decisions.json', 'w') as f:
        json.dump(decision, f, indent=2)
    print('\nwrote outputs/swa_val_results.csv + outputs/decisions.json'
          + (' + neighbors_{train,val,test}.csv' if chosen in neigh else ''))
    print('\nSend the outputs/ folder back. Submission (one variable on the current best) is built with:')
    print('  python stage3_multiling/build_noneng_submission.py Swa_Ken swahili_fixes/outputs '
          'submissions/submission_aka_gha_ranker.csv')


if __name__ == '__main__':
    main()

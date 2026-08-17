#!/usr/bin/env python
"""
STAGE 1 — Hybrid retrieval engine (dense + lexical + RRF) — ENGLISH subsets.

Stage-0 (EXP-R0-1) already falsified lexical+lexical RRF (char+word TF-IDF, -0.0171).
The untested ingredient is a DENSE semantic index. This script evaluates it on the
4 English subsets, within-subset (language/dialect filtering is structural).

Arms (retrieval corpus = subset train questions; queries = subset val questions):
  char     char_wb 3-5gram TF-IDF cosine, min_df=2   (Stage-0 winner — BASELINE)
  bm25     word-level BM25 Okapi                      (lexical alternative)
  dense    BGE-M3 embeddings, exact brute-force cosine (the new ingredient;
           FAISS unnecessary at <=7,624 docs/subset — exact cosine is identical)
  rrf_dc   RRF(dense, char), rrf_k=60                 (the hybrid bet)
  rrf_dcb  RRF(dense, char, bm25), rrf_k=60

Metrics per (subset, arm):
  top-1 copy val R1 / RL    — what the submission ROUGE columns would get
  oracle@3 R1               — max R1 among top-3 candidates: exemplar-quality
                              ceiling for the RAFT dataset (PF-1)

Pre-registered adoption rule (same as Stage-0 EXP-R0-1):
  challenger replaces char iff weighted top-1 R1 gain >= +0.005
  AND no subset drops > 0.01.

The winning retriever's top-10 neighbors are dumped for train (leave-self-out),
val and test -> outputs/neighbors_{split}.csv (input to the RAFT build).

Usage:
    python run_stage1_hybrid_english.py             # full run
    python run_stage1_hybrid_english.py --smoke     # Eng_Ken only, no dump
CPU-only. Dense embeddings cached in emb_cache/ (first run downloads BAAI/bge-m3).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "stage0_retrieval" / "data"
OUT = ROOT / "outputs"
EMB = ROOT / "emb_cache"

ENGLISH = ["Eng_Eth", "Eng_Gha", "Eng_Ken", "Eng_Uga"]
DENSE_MODEL = "BAAI/bge-m3"
RRF_K = 60                      # same fusion constant as Stage-0
TOPK_DUMP = 10
ADOPT_MIN_GAIN = 0.005          # same pre-registered criteria as EXP-R0-1
ADOPT_MAX_SUBSET_DROP = 0.01
ARMS = ["char", "bm25", "dense", "rrf_dc", "rrf_dcb"]

SCORER = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
_TOK = re.compile(r"\w+", re.UNICODE)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def score_pair(ref, hyp):
    if not hyp or not ref:
        return 0.0, 0.0
    s = SCORER.score(ref, hyp)
    return s["rouge1"].fmeasure, s["rougeL"].fmeasure


# ---- index arms ---------------------------------------------------------------

def char_sims(tr_texts, q_texts):
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    Xtr = cv.fit_transform(tr_texts)
    return cosine_similarity(cv.transform(q_texts), Xtr).astype(np.float32)


def bm25_sims(tr_texts, q_texts):
    bm = BM25Okapi([_TOK.findall(t.lower()) for t in tr_texts])
    out = np.empty((len(q_texts), len(tr_texts)), dtype=np.float32)
    for i, q in enumerate(q_texts):
        out[i] = bm.get_scores(_TOK.findall(q.lower()))
    return out


_ST_MODEL = None

def get_model():
    global _ST_MODEL
    if _ST_MODEL is None:
        from sentence_transformers import SentenceTransformer
        log(f"loading {DENSE_MODEL} (CPU)...")
        _ST_MODEL = SentenceTransformer(DENSE_MODEL, device="cpu")
        _ST_MODEL.max_seq_length = 512
    return _ST_MODEL


def embed_cached(subset, split, texts):
    EMB.mkdir(exist_ok=True)
    f = EMB / f"{subset}_{split}.npy"
    if f.exists():
        emb = np.load(f)
        if len(emb) == len(texts):
            return emb
        log(f"cache size mismatch for {f.name} ({len(emb)} vs {len(texts)}) — re-encoding")
    t0 = time.time()
    emb = get_model().encode(texts, batch_size=16, normalize_embeddings=True,
                             show_progress_bar=False).astype(np.float32)
    np.save(f, emb)
    log(f"encoded {subset}/{split}: {len(texts)} texts in {time.time()-t0:.0f}s")
    return emb


def rrf_fuse(sims, rrf_k=RRF_K):
    """Full-ranking RRF, identical to Stage-0's rrf_topk but returns fused scores."""
    n_q, n_d = sims[0].shape
    fused = np.zeros((n_q, n_d), dtype=np.float32)
    rows = np.arange(n_q)[:, None]
    for sim in sims:
        order = np.argsort(-sim, axis=1)
        ranks = np.empty_like(order)
        ranks[rows, order] = np.arange(n_d)[None, :]
        fused += 1.0 / (rrf_k + 1 + ranks)
    return fused


def build_arm_sims(tr_texts, q_texts, q_emb, tr_emb):
    """All 5 arms' [n_q x n_tr] score matrices for one subset."""
    sims = {}
    sims["char"] = char_sims(tr_texts, q_texts)
    sims["bm25"] = bm25_sims(tr_texts, q_texts)
    sims["dense"] = q_emb @ tr_emb.T
    sims["rrf_dc"] = rrf_fuse([sims["dense"], sims["char"]])
    sims["rrf_dcb"] = rrf_fuse([sims["dense"], sims["char"], sims["bm25"]])
    return sims


# ---- evaluation ---------------------------------------------------------------

def eval_subset(sims, refs, tr_answers):
    """Per arm: top-1 R1/RL + oracle@3 R1. Memoized across arms (shared neighbors)."""
    cache = {}  # (row, doc) -> (r1, rL)

    def sc(row, doc):
        key = (row, doc)
        if key not in cache:
            cache[key] = score_pair(refs[row], tr_answers[doc])
        return cache[key]

    res = {}
    for arm, sim in sims.items():
        top3 = np.argsort(-sim, axis=1)[:, :3]
        r1 = np.empty(len(refs)); rl = np.empty(len(refs)); o3 = np.empty(len(refs))
        for i in range(len(refs)):
            pairs = [sc(i, d) for d in top3[i]]
            r1[i], rl[i] = pairs[0]
            o3[i] = max(p[0] for p in pairs)
        res[arm] = {"top1_R1": float(r1.mean()), "top1_RL": float(rl.mean()),
                    "oracle3_R1": float(o3.mean()), "n": len(refs)}
    return res


def weighted(per_subset, arm, key):
    w = np.array([per_subset[s][arm]["n"] for s in per_subset])
    x = np.array([per_subset[s][arm][key] for s in per_subset])
    return float(np.average(x, weights=w))


# ---- winner dump (RAFT input) ---------------------------------------------------

def dump_neighbors(winner, train, val, test, out_rows):
    """Top-10 neighbors per query row for train (leave-self-out) / val / test."""
    for subset in ENGLISH:
        tr = train[train["subset"] == subset].reset_index(drop=True)
        tr_texts = tr["input"].astype(str).tolist()
        tr_emb = embed_cached(subset, "train", tr_texts)
        for split, df in [("train", tr), ("val", val[val["subset"] == subset].reset_index(drop=True)),
                          ("test", test[test["subset"] == subset].reset_index(drop=True))]:
            q_texts = df["input"].astype(str).tolist()
            q_emb = tr_emb if split == "train" else embed_cached(subset, split, q_texts)
            sims = build_arm_sims(tr_texts, q_texts, q_emb, tr_emb)
            score = sims[winner]
            # leave-self-out: a train row must never retrieve itself
            if split == "train":
                np.fill_diagonal(score, -np.inf)
                np.fill_diagonal(sims["char"], -np.inf)
                np.fill_diagonal(sims["dense"], -np.inf)
            top = np.argsort(-score, axis=1)[:, :TOPK_DUMP]
            for i in range(len(df)):
                for rank, d in enumerate(top[i]):
                    out_rows.append({
                        "split": split, "subset": subset, "query_ID": df["ID"][i],
                        "rank": rank, "neighbor_ID": tr["ID"][d],
                        "score": float(score[i, d]),
                        "char_sim": float(sims["char"][i, d]),
                        "dense_sim": float(sims["dense"][i, d]),
                    })
            log(f"dump {subset}/{split}: {len(df)} queries x top-{TOPK_DUMP} ({winner})")


# ---- main -----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Eng_Ken only, no dump")
    ap.add_argument("--skip-dump", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    subsets = ["Eng_Ken"] if args.smoke else ENGLISH

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")

    per_subset = {}
    for subset in subsets:
        tr = train[train["subset"] == subset].reset_index(drop=True)
        va = val[val["subset"] == subset].reset_index(drop=True)
        tr_texts = tr["input"].astype(str).tolist()
        va_texts = va["input"].astype(str).tolist()
        tr_emb = embed_cached(subset, "train", tr_texts)
        va_emb = embed_cached(subset, "val", va_texts)
        log(f"building arms: {subset} (train {len(tr)}, val {len(va)})")
        sims = build_arm_sims(tr_texts, va_texts, va_emb, tr_emb)
        per_subset[subset] = eval_subset(sims, va["output"].astype(str).tolist(),
                                         tr["output"].astype(str).tolist())
        del sims

    # ---- tables ----
    for key, title in [("top1_R1", "top-1 copy R1"), ("top1_RL", "top-1 copy RL"),
                       ("oracle3_R1", "oracle@3 R1 (RAFT exemplar ceiling)")]:
        print(f"\n=== STAGE-1 [{title}] ===")
        print(f"{'subset':9s} {'n_val':>5s} " + " ".join(f"{a:>9s}" for a in ARMS))
        for s in subsets:
            print(f"{s:9s} {per_subset[s]['char']['n']:5d} "
                  + " ".join(f"{per_subset[s][a][key]:9.4f}" for a in ARMS))
        for a in ARMS:
            print(f"  weighted {a}: {weighted(per_subset, a, key):.4f}")

    # ---- pre-registered decision (on top-1 R1, same as EXP-R0-1) ----
    base = weighted(per_subset, "char", "top1_R1")
    decisions = {"baseline_char_weighted_R1": round(base, 4), "smoke": args.smoke,
                 "arms": {}}
    winner, best_gain = "char", 0.0
    for a in ARMS:
        if a == "char":
            continue
        gain = weighted(per_subset, a, "top1_R1") - base
        worst_drop = max(per_subset[s]["char"]["top1_R1"] - per_subset[s][a]["top1_R1"]
                         for s in subsets)
        ok = gain >= ADOPT_MIN_GAIN and worst_drop <= ADOPT_MAX_SUBSET_DROP
        decisions["arms"][a] = {"weighted_R1_gain": round(float(gain), 4),
                                "worst_subset_drop": round(float(worst_drop), 4),
                                "passes_criteria": bool(ok)}
        if ok and gain > best_gain:
            winner, best_gain = a, gain
    decisions["winner"] = winner
    log(f"DECISION: retriever = {winner}"
        + (f" (gain +{best_gain:.4f})" if winner != "char" else " (no challenger passed)"))

    # oracle@3 view of the same decision (informational, for RAFT exemplar choice)
    decisions["oracle3_weighted_R1"] = {a: round(weighted(per_subset, a, "oracle3_R1"), 4)
                                        for a in ARMS}

    rows = [{"subset": s, "arm": a, **per_subset[s][a]} for s in subsets for a in ARMS]
    pd.DataFrame(rows).to_csv(OUT / "stage1_val_results.csv", index=False)
    (OUT / "decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")

    if not (args.smoke or args.skip_dump):
        out_rows = []
        dump_neighbors(winner, train, val, test, out_rows)
        nb = pd.DataFrame(out_rows)
        for split in ["train", "val", "test"]:
            nb[nb["split"] == split].to_csv(OUT / f"neighbors_{split}.csv", index=False)
        log(f"neighbors dumped: {len(nb)} rows -> outputs/neighbors_{{train,val,test}}.csv")

    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    main()

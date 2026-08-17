#!/usr/bin/env python
"""Builds notebooks/stage1b_selection_lab.ipynb (Kaggle selection-lab notebook)."""
import json
from pathlib import Path

MD_INTRO = """\
# Stage 1b — Selection Lab: closing the oracle gap (top-1 0.6264 vs oracle@3 0.7153)

**Goal.** The LB-best (0.574257) copies the dense top-1 neighbor. The oracle says the best of the
top-3 would score 0.7153 weighted R1 — a ~0.089 gap purely in *selection*. This notebook tests
reference-free selectors against the top-1 baseline.

**Selectors** (all reference-free at pick time):
- `top1` — baseline (current LB best behavior)
- `mbr_rouge` — pick the candidate whose answer has max mean pairwise ROUGE vs the other candidates
  (failed on char candidates in Stage 0; retested here on dense candidates)
- `mbr_dense` — pick the candidate whose answer *embedding* is closest to the other candidates' answers
- `gap{tau}` — trust rank-1 when its dense-sim lead over rank-2 >= tau; otherwise fall back to `mbr_dense`
- `ranker` — HistGradientBoosting trained on **train-side leave-self-out labels** (we know which
  candidate truly scores best for 18k train questions), evaluated honestly on val

**Pre-registered adoption (per column, same rule as Stage 0/1):** best selector replaces top-1 iff
weighted val gain >= +0.005 AND no subset drops > 0.01. Eng_Gha is evaluated but never swapped
(its ROUGE columns are model-routed).

**Attach as input dataset** (one Kaggle dataset, any name):
`Train.csv, Val.csv, Test.csv` (from `stage0_retrieval/data/`) +
`neighbors_train.csv, neighbors_val.csv, neighbors_test.csv` (from `stage1_hybrid/outputs/`) +
optionally the `Eng_*_{train,val,test}.npy` question-embedding caches (enables one extra feature).
**Settings:** internet ON; GPU recommended (encodes 18k train answers with BGE-M3, CPU works but slow).

**Bring back:** `val_selection_results.csv`, `selection_decisions.json`, `test_selected.csv`.
"""

C1 = """\
# Cell 1 — setup
import warnings, subprocess, sys
warnings.filterwarnings("ignore")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rouge-score"], check=True)

import os, json, time, glob
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rouge_score import rouge_scorer

ENGLISH = ["Eng_Eth", "Eng_Gha", "Eng_Ken", "Eng_Uga"]
SWAP_SUBSETS = ["Eng_Eth", "Eng_Ken", "Eng_Uga"]   # Eng_Gha ROUGE cols are model-routed
K = 3                        # selection pool = dense top-3 (oracle@3 = 0.7153)
ADOPT_MIN_GAIN = 0.005       # pre-registered, same as EXP-R0-1 / Stage-1
ADOPT_MAX_SUBSET_DROP = 0.01
TAUS = [0.005, 0.01, 0.02, 0.04]
N_JOBS = 4
OUT = "/kaggle/working"

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def find(fname):
    hits = sorted(glob.glob(f"/kaggle/input/**/{fname}", recursive=True))
    assert hits, f"{fname} not found under /kaggle/input - attach the dataset (see header)"
    return hits[0]
"""

C2 = """\
# Cell 2 — load data + neighbors (dense top-K only, English only)
train = pd.read_csv(find("Train.csv"))
val   = pd.read_csv(find("Val.csv"))
test  = pd.read_csv(find("Test.csv"))
nb = {s: pd.read_csv(find(f"neighbors_{s}.csv")) for s in ["train", "val", "test"]}
for s in nb:
    nb[s] = nb[s][(nb[s]["rank"] < K) & nb[s]["subset"].isin(ENGLISH)].copy()
    log(f"neighbors_{s}: {len(nb[s])} candidate rows, {nb[s]['query_ID'].nunique()} queries")

tr_ans = train.set_index("ID")["output"].astype(str)
ref_map = {"train": tr_ans, "val": val.set_index("ID")["output"].astype(str)}
med_words = {s: train.loc[train.subset == s, "output"].astype(str).str.split().str.len().median()
             for s in ENGLISH}
"""

C3 = """\
# Cell 3 — candidate ROUGE labels (train: supervises the ranker; val: evaluates selectors)
def score_many(pairs):
    sc = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    out = []
    for r, h in pairs:
        if not r or not h:
            out.append((0.0, 0.0)); continue
        s = sc.score(r, h)
        out.append((s["rouge1"].fmeasure, s["rougeL"].fmeasure))
    return out

def parallel_scores(pairs):
    idx = [c for c in np.array_split(np.arange(len(pairs)), N_JOBS * 8) if len(c)]
    res = Parallel(n_jobs=N_JOBS)(delayed(score_many)([pairs[i] for i in c]) for c in idx)
    return [x for chunk in res for x in chunk]

for split in ["train", "val"]:
    cache = f"{OUT}/labels_{split}.csv"
    if os.path.exists(cache):
        nb[split] = pd.read_csv(cache); log(f"{split} labels loaded from cache"); continue
    refs = nb[split]["query_ID"].map(ref_map[split]).fillna("").tolist()
    hyps = nb[split]["neighbor_ID"].map(tr_ans).fillna("").tolist()
    t0 = time.time()
    lab = parallel_scores(list(zip(refs, hyps)))
    nb[split]["cand_r1"] = [x[0] for x in lab]
    nb[split]["cand_rl"] = [x[1] for x in lab]
    nb[split].to_csv(cache, index=False)
    log(f"{split}: {len(lab)} candidate labels in {time.time()-t0:.0f}s")

va = nb["val"]
o3 = va.groupby(["subset", "query_ID"])["cand_r1"].max().groupby("subset").mean()
n_by = va.groupby("subset")["query_ID"].nunique()
print("\\noracle@3 R1 by subset (sanity vs Stage-1 wtd 0.7153):")
print(o3.round(4))
print("weighted:", round(float(np.average(o3.loc[n_by.index], weights=n_by)), 4))
"""

C4 = """\
# Cell 4 — answer embeddings (BGE-M3) + reference-free features
import torch
from sentence_transformers import SentenceTransformer
DEV = "cuda" if torch.cuda.is_available() else "cpu"
log(f"encoding train ANSWERS on {DEV} (BGE-M3)")
model = SentenceTransformer("BAAI/bge-m3", device=DEV)
model.max_seq_length = 512

ans_emb = {}
for s in ENGLISH:
    t = train[train.subset == s]
    E = model.encode(t["output"].astype(str).tolist(),
                     batch_size=64 if DEV == "cuda" else 16,
                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    ans_emb.update(zip(t["ID"], E))
    log(f"  {s}: {len(t)} answers encoded")

# question embeddings from the Stage-1 .npy caches (optional feature)
qemb, USE_QEMB = {}, True
for s in ENGLISH:
    for split, df in [("train", train), ("val", val), ("test", test)]:
        hits = glob.glob(f"/kaggle/input/**/{s}_{split}.npy", recursive=True)
        d = df[df.subset == s]
        if not hits or len(np.load(hits[0])) != len(d):
            USE_QEMB = False; break
        qemb.update(zip(d["ID"], np.load(hits[0]).astype(np.float32)))
    if not USE_QEMB:
        break
log(f"question-embedding feature: {'ON' if USE_QEMB else 'OFF (npy caches not attached / mismatched)'}")

def build_features(sub):
    sub = sub.sort_values(["query_ID", "rank"]).reset_index(drop=True)
    sub["ans_words"] = sub["neighbor_ID"].map(tr_ans).str.split().str.len()
    sub["len_dev"] = np.log1p(sub["ans_words"]) - np.log1p(sub["subset"].map(med_words))
    sub["is_stub"] = (sub["ans_words"] < 3).astype(int)
    g = sub.groupby("query_ID")
    sub["dense_gap0"] = g["dense_sim"].transform("max") - sub["dense_sim"]
    sub["char_gap0"] = g["char_sim"].transform("max") - sub["char_sim"]
    top2 = sub[sub["rank"] < 2].pivot_table(index="query_ID", columns="rank", values="dense_sim")
    sub = sub.merge((top2[0] - top2[1]).rename("q_gap01"),
                    left_on="query_ID", right_index=True, how="left")
    sub["q_gap01"] = sub["q_gap01"].fillna(0.0)
    cent = np.zeros(len(sub)); qsim = np.zeros(len(sub))
    for qid, grp in sub.groupby("query_ID", sort=False):
        A = np.stack([ans_emb[n] for n in grp["neighbor_ID"]])
        S = A @ A.T
        cent[grp.index] = (S.sum(1) - np.diag(S)) / max(len(grp) - 1, 1)
        if USE_QEMB:
            qsim[grp.index] = A @ qemb[qid]
    sub["ans_centroid_sim"] = cent
    if USE_QEMB:
        sub["q_ans_sim"] = qsim
    return sub

for split in ["train", "val", "test"]:
    t0 = time.time(); nb[split] = build_features(nb[split])
    log(f"features {split}: {time.time()-t0:.0f}s")

FEATS = ["rank", "dense_sim", "char_sim", "dense_gap0", "char_gap0", "q_gap01",
         "ans_words", "len_dev", "ans_centroid_sim"] + (["q_ans_sim"] if USE_QEMB else [])
print("features:", FEATS)
"""

C5 = """\
# Cell 5 — selectors
def mbr_rouge_scores(sub):
    \"\"\"Mean pairwise ROUGE of each candidate's answer vs the other candidates'. Returns (r1, rl) arrays.\"\"\"
    sc = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    cache = {}
    u1 = np.zeros(len(sub)); ul = np.zeros(len(sub))
    for qid, grp in sub.groupby("query_ID", sort=False):
        ans = [tr_ans[n] for n in grp["neighbor_ID"]]
        m = len(ans); a1 = np.zeros(m); al = np.zeros(m)
        for i in range(m):
            for j in range(i + 1, m):
                key = (ans[i], ans[j]) if ans[i] <= ans[j] else (ans[j], ans[i])
                if key not in cache:
                    if ans[i] == ans[j]:
                        cache[key] = (1.0, 1.0)
                    else:
                        s = sc.score(ans[i], ans[j])
                        cache[key] = (s["rouge1"].fmeasure, s["rougeL"].fmeasure)
                a1[i] += cache[key][0]; a1[j] += cache[key][0]
                al[i] += cache[key][1]; al[j] += cache[key][1]
        u1[grp.index] = a1 / max(m - 1, 1); ul[grp.index] = al / max(m - 1, 1)
    return u1, ul

for split in ["val", "test"]:
    t0 = time.time()
    nb[split]["mbr_r1"], nb[split]["mbr_rl"] = mbr_rouge_scores(nb[split])
    nb[split]["neg_rank"] = -nb[split]["rank"].astype(float)
    log(f"MBR-ROUGE {split}: {time.time()-t0:.0f}s")
nb["train"]["neg_rank"] = -nb["train"]["rank"].astype(float)

# gap heuristic: whole query trusts rank-1 when its dense-sim lead >= tau, else mbr_dense decides
def gap_col(sub, tau):
    return pd.Series(np.where(sub["q_gap01"].values >= tau,
                              sub["neg_rank"].values, sub["ans_centroid_sim"].values),
                     index=sub.index)

for split in ["val", "test"]:
    for tau in TAUS:
        nb[split][f"gap{tau}"] = gap_col(nb[split], tau)

# learned ranker: trained ONLY on train-side leave-self-out labels
from sklearn.ensemble import HistGradientBoostingRegressor
Xtr = pd.get_dummies(nb["train"][FEATS + ["subset"]], columns=["subset"])
rankers = {}
for tgt in ["cand_r1", "cand_rl"]:
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0)
    t0 = time.time(); m.fit(Xtr, nb["train"][tgt]); rankers[tgt] = m
    log(f"ranker[{tgt}] fitted on {len(Xtr)} train candidates in {time.time()-t0:.0f}s")
for split in ["val", "test"]:
    X = pd.get_dummies(nb[split][FEATS + ["subset"]], columns=["subset"]).reindex(
        columns=Xtr.columns, fill_value=0)
    nb[split]["ranker_r1"] = rankers["cand_r1"].predict(X)
    nb[split]["ranker_rl"] = rankers["cand_rl"].predict(X)

SCORE_COL = {"top1": {"r1": "neg_rank", "rl": "neg_rank"},
             "mbr_rouge": {"r1": "mbr_r1", "rl": "mbr_rl"},
             "mbr_dense": {"r1": "ans_centroid_sim", "rl": "ans_centroid_sim"},
             "ranker": {"r1": "ranker_r1", "rl": "ranker_rl"}}
for tau in TAUS:
    SCORE_COL[f"gap{tau}"] = {"r1": f"gap{tau}", "rl": f"gap{tau}"}

def pick(sub, score_col):
    \"\"\"Argmax score per query; <3-word stub answers excluded unless all candidates are stubs.\"\"\"
    s = sub[score_col].astype(float).copy()
    all_stub = sub.groupby("query_ID")["is_stub"].transform("min") == 1
    s[(sub["is_stub"] == 1) & ~all_stub] = -np.inf
    idx = s.groupby(sub["query_ID"]).idxmax()
    chosen = pd.Series(False, index=sub.index); chosen.loc[idx] = True
    return chosen
"""

C6 = """\
# Cell 6 — evaluate on val + pre-registered adoption decision
LAB = {"r1": "cand_r1", "rl": "cand_rl"}

def eval_val(name, col):
    sub = nb["val"]
    chosen = pick(sub, SCORE_COL[name][col])
    per = sub[chosen].groupby("subset").agg(n=("query_ID", "size"), score=(LAB[col], "mean"))
    return per, float(np.average(per["score"], weights=per["n"]))

rows = []
print(f"{'selector':12s} {'wtd R1':>8s} {'wtd RL':>8s}")
for name in SCORE_COL:
    pers = {}
    for col in ["r1", "rl"]:
        per, w = eval_val(name, col)
        pers[col] = (per, w)
        for s, r in per.iterrows():
            rows.append({"selector": name, "column": col, "subset": s,
                         "n": int(r["n"]), "score": float(r["score"])})
    print(f"{name:12s} {pers['r1'][1]:8.4f} {pers['rl'][1]:8.4f}")
orc = float(np.average(o3.loc[n_by.index], weights=n_by))
print(f"{'oracle@3':12s} {orc:8.4f}      (R1 ceiling, not adoptable)")
pd.DataFrame(rows).to_csv(f"{OUT}/val_selection_results.csv", index=False)

def adoption(col):
    base_per, base_w = eval_val("top1", col)
    best, best_gain = "top1", 0.0
    detail = {}
    for name in SCORE_COL:
        if name == "top1":
            continue
        per, w = eval_val(name, col)
        gain = w - base_w
        worst = float((base_per["score"] - per["score"]).max())
        ok = gain >= ADOPT_MIN_GAIN and worst <= ADOPT_MAX_SUBSET_DROP
        detail[name] = {"weighted_gain": round(gain, 4), "worst_subset_drop": round(worst, 4),
                        "passes": bool(ok)}
        if ok and gain > best_gain:
            best, best_gain = name, gain
    return best, round(best_gain, 4), round(base_w, 4), detail

decisions = {"K": K, "adopt_min_gain": ADOPT_MIN_GAIN, "use_qemb_feature": bool(USE_QEMB)}
for col in ["r1", "rl"]:
    best, gain, base_w, detail = adoption(col)
    decisions[f"Target{col.upper()}"] = {"winner": best, "gain_vs_top1": gain,
                                          "top1_weighted": base_w, "all": detail}
    log(f"DECISION [{col}]: {best} (gain +{gain} over top1 {base_w})")

# per-subset table for the winners
for col in ["r1", "rl"]:
    best = decisions[f"Target{col.upper()}"]["winner"]
    bp, _ = eval_val("top1", col); wp, _ = eval_val(best, col)
    t = bp.join(wp, lsuffix="_top1", rsuffix=f"_{best}")
    print(f"\\n[{col}] top1 vs {best} per subset:"); print(t.round(4))

with open(f"{OUT}/selection_decisions.json", "w") as f:
    json.dump(decisions, f, indent=2)
"""

C7 = """\
# Cell 7 — apply winning selectors to TEST -> test_selected.csv (local build script swaps it in)
rows = []
for col in ["r1", "rl"]:
    name = decisions[f"Target{col.upper()}"]["winner"]
    chosen = pick(nb["test"], SCORE_COL[name][col])
    sel = nb["test"][chosen]
    for _, r in sel.iterrows():
        rows.append({"column": {"r1": "TargetR1F1", "rl": "TargetRLF1"}[col],
                     "selector": name, "subset": r["subset"], "query_ID": r["query_ID"],
                     "rank_chosen": int(r["rank"]), "neighbor_ID": r["neighbor_ID"],
                     "answer": tr_ans[r["neighbor_ID"]]})
out = pd.DataFrame(rows)
out.to_csv(f"{OUT}/test_selected.csv", index=False)
log(f"test_selected.csv: {len(out)} rows "
    f"({out[out['rank_chosen'] > 0].shape[0]} picks differ from top-1)")
print(out.groupby(['column', 'subset'])['rank_chosen'].mean().round(3))
print("\\nNOTE: Eng_Gha rows are included for completeness but are NOT swapped into the submission")
print("(model-routed). Bring back: val_selection_results.csv, selection_decisions.json, test_selected.csv")
"""

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                           "outputs": [], "source": s})

md(MD_INTRO)
for c in [C1, C2, C3, C4, C5, C6, C7]:
    code(c)

nbk = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
       "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                   "name": "python3"},
                    "language_info": {"name": "python", "version": "3.11"}}}
out = Path(__file__).resolve().parent / "stage1b_selection_lab.ipynb"
out.write_text(json.dumps(nbk, indent=1), encoding="utf-8")
print(f"wrote {out}")

#!/usr/bin/env python
"""
STAGE 0 — Retrieval-only pipeline (ITU Multilingual Health QA).

Runs the full experiment queue from docs/current_plan.md (2026-06-11) and builds
the final submission:

  EXP-R0-1  Hybrid lexical retrieval (char TF-IDF vs RRF(char, word))   — picks retriever
  EXP-R0-2  Top-k MBR consensus selection (k in {3,5,10}, R1/RL utility) — picks selection per column
  EXP-R0-3  Per-subset routing (retrieval vs model) + low-sim tau fallback
  EXP-R0-4  Build + audit outputs/submission_stage0_retrieval.csv

All decisions are made automatically against the pre-registered criteria and
logged to outputs/decisions.json. Everything is CPU-only.

Usage:
    python run_stage0.py            # full run (~20-45 min CPU)
    python run_stage0.py --smoke    # ~3 min end-to-end sanity check (subsampled; NOT submittable)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

# ---- pre-registered config (docs/current_plan.md 2026-06-11) -----------------
JUDGE_ONLY = {"Amh_Eth"}          # ROUGE structurally ~0 (metric artifact) -> model answers, all columns
RRF_K = 60
TOPK = 10
K_SWEEP = [3, 5, 10]
TAU_SWEEP = [0.3, 0.4, 0.5]       # 0 (off) is always evaluated as the baseline
HYBRID_MIN_GAIN = 0.005           # EXP-R0-1 success criterion (weighted R1)
HYBRID_MAX_SUBSET_DROP = 0.01
CONSENSUS_MIN_GAIN = 0.01         # EXP-R0-2 success criterion (per column)
TAU_MIN_GAIN = 0.002              # tau must beat tau=0 by this to be adopted
COLUMNS = ["TargetR1F1", "TargetRLF1"]   # TargetLLM is never touched
COL_METRIC = {"TargetR1F1": "rouge1", "TargetRLF1": "rougeL"}

SCORER = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def score_pair(ref, hyp):
    """Both F1s in one call. Returns (r1, rL)."""
    if not hyp or not ref:
        return 0.0, 0.0
    s = SCORER.score(ref, hyp)
    return s["rouge1"].fmeasure, s["rougeL"].fmeasure


# ---- data loading -------------------------------------------------------------

def load_model_val_preds(val):
    """Per-row model val predictions: dict val-ID -> prediction text."""
    preds = {}
    aq = pd.read_csv(DATA / "model_preds" / "aq14b_val_predictions.csv")
    for _, r in aq.iterrows():
        preds[r["id"]] = str(r["prediction"])
    sun = pd.read_csv(DATA / "model_preds" / "sunbird_luganda_val.csv")
    lug = val[val["subset"] == "Lug_Uga"].reset_index(drop=True)
    if len(sun) != len(lug):
        log(f"WARNING: Sunbird val preds ({len(sun)}) != Lug_Uga val rows ({len(lug)}); skipping Luganda model preds")
    else:
        # order-aligned (verified 99.6% exact question match)
        for vid, p in zip(lug["ID"], sun["prediction"]):
            preds[vid] = str(p)
    return preds  # Aka_Gha intentionally absent: no per-row mT5 val preds exist


# ---- retrieval ----------------------------------------------------------------

def fit_retrieval(tr_texts, q_texts):
    """Returns (char_sim, word_sim) dense matrices [n_query x n_train]."""
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    Xtr_c = cv.fit_transform(tr_texts)
    sim_c = cosine_similarity(cv.transform(q_texts), Xtr_c)
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)
    Xtr_w = wv.fit_transform(tr_texts)
    sim_w = cosine_similarity(wv.transform(q_texts), Xtr_w)
    return sim_c, sim_w


def topk_from_sim(sim, k):
    return np.argsort(-sim, axis=1)[:, :k]


def rrf_topk(sims, k, rrf_k=RRF_K):
    """Reciprocal-rank fusion of multiple sim matrices -> fused top-k doc indices."""
    n_q, n_d = sims[0].shape
    fused = np.zeros((n_q, n_d))
    rows = np.arange(n_q)[:, None]
    for sim in sims:
        order = np.argsort(-sim, axis=1)
        ranks = np.empty_like(order)
        ranks[rows, order] = np.arange(n_d)[None, :]
        fused += 1.0 / (rrf_k + 1 + ranks)
    return np.argsort(-fused, axis=1)[:, :k]


# ---- selection ----------------------------------------------------------------

def mbr_select(top_docs, answers, k, metric_idx, pair_cache):
    """
    MBR consensus: among the first k retrieved answers, pick the one with max
    mean pairwise ROUGE F1 vs the other k-1. k=1 -> top-1 copy.
    pair_cache memoizes pairwise (doc_i, doc_j) -> (r1, rL) across rows (per subset).
    Returns chosen doc index per row.
    """
    n = len(top_docs)
    chosen = np.empty(n, dtype=int)
    for r in range(n):
        docs = top_docs[r][:k]
        if k == 1 or len(set(answers[d] for d in docs)) == 1:
            chosen[r] = docs[0]
            continue
        m = len(docs)
        util = np.zeros(m)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = docs[i], docs[j]
                key = (a, b) if a <= b else (b, a)
                if key not in pair_cache:
                    if answers[a] == answers[b]:
                        pair_cache[key] = (1.0, 1.0)
                    else:
                        pair_cache[key] = score_pair(answers[a], answers[b])
                v = pair_cache[key][metric_idx]
                util[i] += v
                util[j] += v
        chosen[r] = docs[int(np.argmax(util))]  # argmax ties -> lowest rank (preserves retrieval order)
    return chosen


# ---- evaluation ---------------------------------------------------------------

def eval_rows(refs, hyps):
    """Per-row (r1, rL) arrays."""
    out = np.array([score_pair(r, h) for r, h in zip(refs, hyps)])
    return out[:, 0], out[:, 1]


def weighted(per_subset, key, nkey="n"):
    w = np.array([v[nkey] for v in per_subset.values()])
    x = np.array([v[key] for v in per_subset.values()])
    return float(np.average(x, weights=w))


def print_table(title, per_subset, keys):
    print(f"\n=== {title} ===")
    hdr = "subset    n_val " + " ".join(f"{k:>10}" for k in keys)
    print(hdr)
    for s, v in sorted(per_subset.items()):
        print(f"{s:9s} {v['n']:5d} " + " ".join(f"{v[k]:10.4f}" for k in keys))
    for k in keys:
        print(f"  weighted {k}: {weighted(per_subset, k):.4f}")


# ---- main pipeline ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="subsampled sanity run (NOT submittable)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    sample = pd.read_csv(DATA / "SampleSubmission.csv")
    merged = pd.read_csv(DATA / "model_preds" / "submission_merged_best.csv").set_index("ID")
    model_val = load_model_val_preds(val)

    if args.smoke:
        log("SMOKE MODE: subsampling val to 60 rows/subset, test to 40 rows/subset")
        val = val.sample(frac=1, random_state=0).groupby("subset").head(60).reset_index(drop=True)
        test = test.sample(frac=1, random_state=0).groupby("subset").head(40).reset_index(drop=True)

    subsets = [s for s in sorted(train["subset"].unique()) if s not in JUDGE_ONLY]
    decisions = {"smoke": args.smoke, "judge_only_subsets": sorted(JUDGE_ONLY)}

    # ---------------- per-subset retrieval state (val) ----------------
    state = {}
    for s in subsets:
        tr = train[train["subset"] == s].reset_index(drop=True)
        va = val[val["subset"] == s].reset_index(drop=True)
        sim_c, sim_w = fit_retrieval(tr["input"].fillna("").tolist(), va["input"].fillna("").tolist())
        state[s] = {
            "tr": tr, "va": va,
            "answers": tr["output"].fillna("").astype(str).tolist(),
            "top_char": topk_from_sim(sim_c, TOPK),
            "top_fused": rrf_topk([sim_c, sim_w], TOPK),
            "conf": sim_c.max(axis=1),     # retrieval confidence = best char-sim anywhere
            "pair_cache": {},
        }
        log(f"retrieval fitted: {s} (train {len(tr)}, val {len(va)})")

    # ---------------- EXP-R0-1: char-only vs hybrid (top-1 copy) ----------------
    r01 = {}
    for s in subsets:
        st = state[s]
        refs = st["va"]["output"].fillna("").astype(str).tolist()
        c_r1, c_rl = eval_rows(refs, [st["answers"][d] for d in st["top_char"][:, 0]])
        f_r1, f_rl = eval_rows(refs, [st["answers"][d] for d in st["top_fused"][:, 0]])
        r01[s] = {"n": len(refs), "char_R1": c_r1.mean(), "char_RL": c_rl.mean(),
                  "hybrid_R1": f_r1.mean(), "hybrid_RL": f_rl.mean()}
    print_table("EXP-R0-1: top-1 copy — char vs hybrid(RRF char+word)", r01,
                ["char_R1", "hybrid_R1", "char_RL", "hybrid_RL"])
    gain = weighted(r01, "hybrid_R1") - weighted(r01, "char_R1")
    worst_drop = max(v["char_R1"] - v["hybrid_R1"] for v in r01.values())
    use_hybrid = gain > HYBRID_MIN_GAIN and worst_drop <= HYBRID_MAX_SUBSET_DROP
    retriever = "hybrid" if use_hybrid else "char"
    decisions["EXP-R0-1"] = {"retriever": retriever, "weighted_R1_gain": round(gain, 4),
                             "worst_subset_drop": round(worst_drop, 4)}
    log(f"EXP-R0-1 decision: retriever = {retriever} (gain {gain:+.4f}, worst drop {worst_drop:.4f})")
    top_key = "top_fused" if use_hybrid else "top_char"

    # ---------------- EXP-R0-2: top-k MBR consensus ----------------
    # metric_idx: 0 = rouge1 utility, 1 = rougeL utility
    sel_results = {}   # (k, metric_idx) -> per_subset table + per-row chosen docs
    for metric_idx, mname in [(0, "R1"), (1, "RL")]:
        for k in [1] + K_SWEEP:
            tag = f"k{k}_{mname}"
            per, chosen_all = {}, {}
            for s in subsets:
                st = state[s]
                refs = st["va"]["output"].fillna("").astype(str).tolist()
                chosen = mbr_select(st[top_key], st["answers"], k, metric_idx, st["pair_cache"])
                r1, rl = eval_rows(refs, [st["answers"][d] for d in chosen])
                per[s] = {"n": len(refs), "R1": r1.mean(), "RL": rl.mean()}
                chosen_all[s] = chosen
            sel_results[tag] = {"per": per, "chosen": chosen_all}
            log(f"EXP-R0-2 {tag}: weighted R1 {weighted(per,'R1'):.4f} | RL {weighted(per,'RL'):.4f}")

    decisions["EXP-R0-2"] = {}
    col_sel = {}
    for col in COLUMNS:
        mname = "R1" if col == "TargetR1F1" else "RL"
        mkey = mname  # evaluate the column on its own metric
        base = weighted(sel_results[f"k1_{mname}"]["per"], mkey)
        best_tag, best_score = f"k1_{mname}", base
        for k in K_SWEEP:
            sc = weighted(sel_results[f"k{k}_{mname}"]["per"], mkey)
            if sc > best_score:
                best_tag, best_score = f"k{k}_{mname}", sc
        adopted = best_score > base + CONSENSUS_MIN_GAIN
        col_sel[col] = best_tag if adopted else f"k1_{mname}"
        decisions["EXP-R0-2"][col] = {
            "selection": col_sel[col], "top1_weighted": round(base, 4),
            "best_weighted": round(best_score, 4), "consensus_adopted": bool(adopted)}
        log(f"EXP-R0-2 decision [{col}]: {col_sel[col]} "
            f"(top-1 {base:.4f} -> best {best_score:.4f}, adopted={adopted})")

    # ---------------- EXP-R0-3: routing + tau fallback ----------------
    # Per-row val data per column: retrieval output vs model output
    decisions["EXP-R0-3"] = {}
    routing = {c: {} for c in COLUMNS}
    taus = {}
    final_val = {}
    for col in COLUMNS:
        mname = "R1" if col == "TargetR1F1" else "RL"
        midx = 0 if mname == "R1" else 1
        chosen_all = sel_results[col_sel[col]]["chosen"]
        per_route = {}
        rowdata = {}  # subset -> dict(refs, ret, mod, conf)
        for s in subsets:
            st = state[s]
            refs = st["va"]["output"].fillna("").astype(str).tolist()
            ret = [st["answers"][d] for d in chosen_all[s]]
            mod = [model_val.get(vid) for vid in st["va"]["ID"]]
            have_model = all(m is not None for m in mod)
            ret_s = eval_rows(refs, ret)[midx].mean()
            mod_s = eval_rows(refs, [m or "" for m in mod])[midx].mean() if have_model else None
            route = "model" if (mod_s is not None and mod_s > ret_s) else "retrieval"
            routing[col][s] = route
            per_route[s] = {"n": len(refs), "retrieval": ret_s,
                            "model": (mod_s if mod_s is not None else float("nan")),
                            "routed": mod_s if route == "model" else ret_s}
            rowdata[s] = {"refs": refs, "ret": ret, "mod": mod, "conf": st["conf"],
                          "have_model": have_model, "route": route}
        print_table(f"EXP-R0-3 [{col}]: retrieval vs model ({mname})", per_route,
                    ["retrieval", "model", "routed"])

        # tau fallback: within retrieval-routed subsets that have model preds
        def routed_weighted(tau):
            tot_n, tot = 0, 0.0
            for s in subsets:
                rd = rowdata[s]
                if rd["route"] == "model":
                    hyps = [m or "" for m in rd["mod"]]
                elif tau > 0 and rd["have_model"]:
                    hyps = [m if (c < tau and m) else r
                            for r, m, c in zip(rd["ret"], rd["mod"], rd["conf"])]
                else:
                    hyps = rd["ret"]
                sc = eval_rows(rd["refs"], hyps)[midx].mean()
                tot += sc * len(rd["refs"])
                tot_n += len(rd["refs"])
            return tot / tot_n

        base = routed_weighted(0.0)
        tau_best, tau_score = 0.0, base
        for tau in TAU_SWEEP:
            sc = routed_weighted(tau)
            log(f"EXP-R0-3 [{col}] tau={tau}: weighted {mname} {sc:.4f} (tau=0: {base:.4f})")
            if sc > tau_score:
                tau_best, tau_score = tau, sc
        if tau_score <= base + TAU_MIN_GAIN:
            tau_best, tau_score = 0.0, base
        taus[col] = tau_best
        final_val[col] = tau_score
        decisions["EXP-R0-3"][col] = {
            "routing": routing[col], "tau": tau_best,
            "weighted_val": round(tau_score, 4),
            "note": "Aka_Gha has no per-row model val preds -> retrieval, no fallback"}
        log(f"EXP-R0-3 decision [{col}]: tau={tau_best}, final weighted val {mname} = {tau_score:.4f}")

    # ---------------- EXP-R0-4: build the test submission ----------------
    log("EXP-R0-4: test-side retrieval + assembly")
    test_rows = {}  # ID -> {col: text}
    for s in subsets:
        tr = train[train["subset"] == s].reset_index(drop=True)
        te = test[test["subset"] == s].reset_index(drop=True)
        answers = tr["output"].fillna("").astype(str).tolist()
        sim_c, sim_w = fit_retrieval(tr["input"].fillna("").tolist(), te["input"].fillna("").tolist())
        tops = rrf_topk([sim_c, sim_w], TOPK) if retriever == "hybrid" else topk_from_sim(sim_c, TOPK)
        conf = sim_c.max(axis=1)
        cache = {}
        for col in COLUMNS:
            mname = "R1" if col == "TargetR1F1" else "RL"
            midx = 0 if mname == "R1" else 1
            k = int(col_sel[col].split("_")[0][1:])
            if routing[col][s] == "model":
                vals = [merged.loc[tid, col] for tid in te["ID"]]
            else:
                chosen = mbr_select(tops, answers, k, midx, cache)
                vals = [answers[d] for d in chosen]
                if taus[col] > 0:
                    vals = [merged.loc[tid, col] if c < taus[col] else v
                            for tid, v, c in zip(te["ID"], vals, conf)]
            for tid, v in zip(te["ID"], vals):
                test_rows.setdefault(tid, {})[col] = v
        log(f"  test subset done: {s} (n={len(te)}, route R1={routing['TargetR1F1'][s]}, RL={routing['TargetRLF1'][s]})")

    # assemble in SampleSubmission ID order
    sub = sample.copy().set_index("ID")
    test_subset = test.set_index("ID")["subset"]
    n_built = 0
    for tid in sub.index:
        if tid not in test_subset.index:      # smoke mode: unsampled rows keep merged values
            for c in ["TargetR1F1", "TargetRLF1", "TargetLLM"]:
                sub.loc[tid, c] = merged.loc[tid, c]
            continue
        s = test_subset[tid]
        if s in JUDGE_ONLY:
            for c in ["TargetR1F1", "TargetRLF1", "TargetLLM"]:
                sub.loc[tid, c] = merged.loc[tid, c]
        else:
            sub.loc[tid, "TargetR1F1"] = test_rows[tid]["TargetR1F1"]
            sub.loc[tid, "TargetRLF1"] = test_rows[tid]["TargetRLF1"]
            sub.loc[tid, "TargetLLM"] = merged.loc[tid, "TargetLLM"]   # never touched
        n_built += 1
    sub = sub.reset_index()

    # ---------------- audit ----------------
    fname = "submission_stage0_retrieval_SMOKE.csv" if args.smoke else "submission_stage0_retrieval.csv"
    audit = []
    audit.append(f"rows: {len(sub)} (expected {len(sample)})")
    audit.append(f"ID order matches SampleSubmission: {bool((sub['ID'] == sample['ID']).all())}")
    empties = int((sub[['TargetR1F1', 'TargetRLF1', 'TargetLLM']].isna() |
                   (sub[['TargetR1F1', 'TargetRLF1', 'TargetLLM']].astype(str).apply(lambda c: c.str.strip()) == "")).sum().sum())
    audit.append(f"empty/NaN cells: {empties}")
    stubs = int((sub["TargetR1F1"].astype(str).str.split().str.len() < 3).sum())
    audit.append(f"TargetR1F1 rows with <3 words: {stubs}")
    full_test = pd.read_csv(DATA / "Test.csv")
    counts = full_test["subset"].value_counts().to_dict()
    audit.append(f"per-subset test counts: {counts}")
    dup_r1 = int(sub["TargetR1F1"].duplicated().sum())
    audit.append(f"duplicate TargetR1F1 answers (expected with kNN-copy): {dup_r1}")
    ok = (len(sub) == len(sample)) and (sub["ID"] == sample["ID"]).all() and empties == 0
    audit.append(f"AUDIT {'PASSED' if ok else 'FAILED'}" + (" (smoke run — file is NOT submittable)" if args.smoke else ""))

    sub.to_csv(OUT / fname, index=False)
    (OUT / "audit_report.txt").write_text("\n".join(audit), encoding="utf-8")
    decisions["EXP-R0-4"] = {"file": fname, "audit_passed": bool(ok),
                             "final_weighted_val": {c: round(final_val[c], 4) for c in COLUMNS}}
    (OUT / "decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")

    print("\n=== AUDIT ===")
    print("\n".join(audit))
    print(f"\nFinal weighted val: R1(TargetR1F1)={final_val['TargetR1F1']:.4f}  "
          f"RL(TargetRLF1)={final_val['TargetRLF1']:.4f}")
    print(f"(LB-best comparators: R1F1 0.3872, RLF1 0.2767; Judge column untouched at 0.6922)")
    print(f"\nOutputs in {OUT}:\n  {fname}\n  decisions.json\n  audit_report.txt")
    log(f"done in {time.time() - t0:.0f}s")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

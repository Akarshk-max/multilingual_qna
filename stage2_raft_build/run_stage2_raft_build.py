#!/usr/bin/env python
"""
STAGE 2 — Deterministic filter & rerank → RAFT exemplar datasets (English subsets).

Takes Phase-1 fused shortlists (neighbors_{train,val,test}.csv) and builds exemplar
sets with strict deterministic rules — no neural cross-encoder.

Pipeline per query row (within subset):
  1. Exclusion (train only): drop self + exact (question, answer) twins.
     Val/test: no self/twin exclusions (corpus is train; plan PF-1).
  2. Diversity rerank: walk ranked candidates; skip exact-answer duplicates.
  3. Threshold & budget: accept only neighbors with quality_sim >= MIN_QUALITY_SIM;
     target K=3 but never pad with below-threshold noise (may end with 0–2).
  4. Ordering: exemplars worst→best similarity; most-similar LAST (recency bias).

Exemplars are always whole Q-A pairs — never truncated.

Usage:
    python run_stage2_raft_build.py
    python run_stage2_raft_build.py --smoke          # Eng_Ken train only
    python run_stage2_raft_build.py --neighbors-dir ../stage1_hybrid/outputs
"""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "stage0_retrieval" / "data"
NEIGHBORS_DEFAULT = ROOT.parent / "stage1_hybrid" / "outputs"
OUT = ROOT / "outputs"

ENGLISH = ["Eng_Eth", "Eng_Gha", "Eng_Ken", "Eng_Uga"]
K_TARGET = 3
MIN_QUALITY_SIM = 0.40  # max(dense_sim, char_sim) floor; cap K naturally below 3

_WS = re.compile(r"\s+")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFC", text)
    return _WS.sub(" ", text).strip()


def fmt_block(q, a, subset):
    """AQ14B run-2 prompt format."""
    return f"question: {q} context: <{subset}>\n\nanswer: {a}"


def quality_sim(row):
    return max(float(row["dense_sim"]), float(row["char_sim"]))


def select_exemplars(cands, query_q, query_a, train_lookup, *, apply_leak_guard, min_quality_sim):
    """Greedy filter + diversity rerank on a rank-sorted candidate list."""
    q_q, q_a = norm_text(query_q), norm_text(query_a)
    selected = []
    seen_answers = set()

    for _, row in cands.iterrows():
        if quality_sim(row) < min_quality_sim:
            continue

        nid = row["neighbor_ID"]
        if nid not in train_lookup:
            continue
        n_q, n_a = train_lookup[nid]

        if apply_leak_guard:
            if norm_text(n_q) == q_q and norm_text(n_a) == q_a:
                continue

        n_a_norm = norm_text(n_a)
        if n_a_norm in seen_answers:
            continue

        selected.append({
            "neighbor_ID": nid,
            "question": n_q,
            "answer": n_a,
            "score": float(row["score"]),
            "char_sim": float(row["char_sim"]),
            "dense_sim": float(row["dense_sim"]),
            "quality_sim": quality_sim(row),
        })
        seen_answers.add(n_a_norm)
        if len(selected) >= K_TARGET:
            break

    selected.sort(key=lambda x: x["score"])
    return selected


def build_raft_prompt(query_q, query_a, exemplars, subset, *, for_inference=False):
    blocks = [fmt_block(ex["question"], ex["answer"], subset) for ex in exemplars]
    if for_inference:
        blocks.append(f"question: {query_q} context: <{subset}>\n\nanswer:")
    else:
        blocks.append(fmt_block(query_q, query_a, subset))
    return "\n\n".join(blocks)


def row_to_record(split, subset, row_id, query_q, query_a, exemplars):
    rec = {
        "ID": row_id,
        "subset": subset,
        "split": split,
        "input": query_q,
        "output": query_a,
        "n_exemplars": len(exemplars),
    }
    for i in range(K_TARGET):
        k = i + 1
        if i < len(exemplars):
            ex = exemplars[i]
            rec[f"ex{k}_ID"] = ex["neighbor_ID"]
            rec[f"ex{k}_question"] = ex["question"]
            rec[f"ex{k}_answer"] = ex["answer"]
            rec[f"ex{k}_score"] = ex["score"]
            rec[f"ex{k}_quality_sim"] = ex["quality_sim"]
        else:
            rec[f"ex{k}_ID"] = ""
            rec[f"ex{k}_question"] = ""
            rec[f"ex{k}_answer"] = ""
            rec[f"ex{k}_score"] = ""
            rec[f"ex{k}_quality_sim"] = ""
    rec["raft_prompt"] = build_raft_prompt(
        query_q, query_a, exemplars, subset,
        for_inference=(split == "test"),
    )
    return rec


def process_split(split, neighbors, query_df, train_lookup, subsets, smoke, min_quality_sim):
    apply_leak_guard = split == "train"
    rows = []
    audit = []

    qdf = query_df[query_df["subset"].isin(subsets)].copy()
    if smoke and split != "train":
        return rows, audit

    for subset in subsets:
        sub_q = qdf[qdf["subset"] == subset]
        sub_nb = neighbors[(neighbors["split"] == split) & (neighbors["subset"] == subset)]
        for _, qrow in sub_q.iterrows():
            qid = qrow["ID"]
            cands = sub_nb[sub_nb["query_ID"] == qid].sort_values("rank")
            q_out = qrow["output"] if "output" in qrow and pd.notna(qrow["output"]) else ""
            exs = select_exemplars(
                cands,
                qrow["input"],
                q_out,
                train_lookup,
                apply_leak_guard=apply_leak_guard,
                min_quality_sim=min_quality_sim,
            )
            rows.append(row_to_record(split, subset, qid, qrow["input"], q_out, exs))
            audit.append({
                "split": split,
                "subset": subset,
                "query_ID": qid,
                "n_exemplars": len(exs),
                "top_quality_sim": exs[-1]["quality_sim"] if exs else 0.0,
            })
        sub_audit = [a for a in audit if a["subset"] == subset and a["split"] == split]
        mean_k = sum(a["n_exemplars"] for a in sub_audit) / max(len(sub_audit), 1)
        log(f"{split}/{subset}: {len(sub_q)} rows, mean k={mean_k:.2f}")

    return rows, audit


def summarize_audit(audit_rows, min_quality_sim):
    df = pd.DataFrame(audit_rows)
    summary = {"MIN_QUALITY_SIM": min_quality_sim, "K_TARGET": K_TARGET, "by_split_subset": {}}
    for (split, subset), g in df.groupby(["split", "subset"]):
        key = f"{split}/{subset}"
        summary["by_split_subset"][key] = {
            "n": int(len(g)),
            "mean_k": round(float(g["n_exemplars"].mean()), 3),
            "k_hist": {str(k): int(v) for k, v in g["n_exemplars"].value_counts().sort_index().items()},
            "pct_k0": round(float((g["n_exemplars"] == 0).mean()), 4),
            "pct_k_lt3": round(float((g["n_exemplars"] < K_TARGET).mean()), 4),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Eng_Ken train split only")
    ap.add_argument("--neighbors-dir", type=Path, default=NEIGHBORS_DEFAULT)
    ap.add_argument("--min-quality-sim", type=float, default=MIN_QUALITY_SIM)
    args = ap.parse_args()
    min_quality_sim = args.min_quality_sim

    OUT.mkdir(exist_ok=True)
    subsets = ["Eng_Ken"] if args.smoke else ENGLISH
    nb_dir = args.neighbors_dir

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")

    train_lookup = {
        r["ID"]: (str(r["input"]), str(r["output"]))
        for _, r in train.iterrows()
    }

    all_audit = []
    for split in ["train", "val", "test"]:
        nb_path = nb_dir / f"neighbors_{split}.csv"
        if not nb_path.exists():
            if args.smoke and split != "train":
                continue
            raise FileNotFoundError(f"Missing {nb_path} — run Stage-1 neighbor dump first.")

        neighbors = pd.read_csv(nb_path)
        query_df = {"train": train, "val": val, "test": test}[split]
        rows, audit = process_split(
            split, neighbors, query_df, train_lookup, subsets, args.smoke, min_quality_sim,
        )
        all_audit.extend(audit)

        if not rows:
            continue
        out_name = f"{split}_raft.csv"
        pd.DataFrame(rows).to_csv(OUT / out_name, index=False)
        log(f"wrote {out_name}: {len(rows)} rows")

    summary = summarize_audit(all_audit, min_quality_sim)
    (OUT / "build_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(all_audit).to_csv(OUT / "exemplar_audit.csv", index=False)

    print("\n=== STAGE-2 exemplar counts ===")
    for key, stats in summary["by_split_subset"].items():
        print(f"{key:16s} n={stats['n']:5d}  mean_k={stats['mean_k']:.2f}  "
              f"k_hist={stats['k_hist']}  pct_k0={stats['pct_k0']:.1%}")
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    main()

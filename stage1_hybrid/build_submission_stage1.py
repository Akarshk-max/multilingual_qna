#!/usr/bin/env python
"""
STAGE 1 — build submission_stage1_dense_copy.csv.

One variable vs the live LB-best (0.519238, submission_stage0_retrieval.csv):
TargetR1F1 + TargetRLF1 on Eng_Eth / Eng_Ken / Eng_Uga are replaced with the
BGE-M3 dense top-1 retrieved train answer (from outputs/neighbors_test.csv).

Justification (stage1_val_results.csv): dense top-1 beats the live source on
both columns for these 3 subsets (R1 0.5946/0.7988/0.7672 vs 0.5572/0.6257/0.5747;
RL 0.5616/0.7702/0.7329 vs 0.5263/0.5758/0.5183). Eng_Gha stays model-routed
(model 0.4567/0.2767 > dense copy 0.3663/0.2245). Non-English rows, Amh_Eth and
the whole TargetLLM column are byte-identical to the live file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "stage0_retrieval" / "data"
LIVE = ROOT.parent / "stage0_retrieval" / "outputs" / "submission_stage0_retrieval.csv"
SUBS = ROOT.parent / "submissions"
SWAP_SUBSETS = ["Eng_Eth", "Eng_Ken", "Eng_Uga"]   # Eng_Gha stays model-routed

train = pd.read_csv(DATA / "Train.csv").set_index("ID")
test = pd.read_csv(DATA / "Test.csv")
sample = pd.read_csv(DATA / "SampleSubmission.csv")
live = pd.read_csv(LIVE)
nb = pd.read_csv(ROOT / "outputs" / "neighbors_test.csv")

ranked = nb.sort_values("rank").groupby("query_ID")["neighbor_ID"].apply(list)
sub = live.copy()
audit = []

def pick_answer(tid):
    """Top-ranked neighbor whose answer isn't a <3-word stub (stubs lose ROUGE recall)."""
    for nid in ranked[tid]:
        ans = str(train.loc[nid, "output"])
        if len(ans.split()) >= 3:
            return ans
    return str(train.loc[ranked[tid][0], "output"])

changed = 0
stub_skips = 0
for subset in SWAP_SUBSETS:
    ids = test.loc[test["subset"] == subset, "ID"]
    missing = [i for i in ids if i not in ranked.index]
    assert not missing, f"{subset}: {len(missing)} test IDs missing from neighbors_test.csv"
    for tid in ids:
        ans = pick_answer(tid)
        if ans != str(train.loc[ranked[tid][0], "output"]):
            stub_skips += 1
        assert ans and ans.lower() != "nan"
        m = sub["ID"] == tid
        sub.loc[m, "TargetR1F1"] = ans
        sub.loc[m, "TargetRLF1"] = ans
        changed += 1
    audit.append(f"swapped {subset}: {len(ids)} rows -> dense top-1 copy")
audit.append(f"stub guard: {stub_skips} rows took a lower-ranked non-stub neighbor")

# ---- audit ----
audit.append(f"rows: {len(sub)} (expected 2618)")
audit.append(f"ID order matches SampleSubmission: {bool((sub['ID'] == sample['ID']).all())}")
audit.append(f"empty/NaN cells: {int(sub.isna().sum().sum()) + int((sub.astype(str) == '').sum().sum())}")
audit.append(f"rows changed vs live file: {changed} (expected {sum((test['subset'] == s).sum() for s in SWAP_SUBSETS)})")
diff_llm = int((sub['TargetLLM'].astype(str) != live['TargetLLM'].astype(str)).sum())
audit.append(f"TargetLLM cells changed: {diff_llm} (expected 0)")
untouched = ~test["subset"].isin(SWAP_SUBSETS).values
for col in ["TargetR1F1", "TargetRLF1"]:
    d = int((sub.loc[untouched, col].astype(str) != live.loc[untouched, col].astype(str)).sum())
    audit.append(f"untouched-subset {col} cells changed: {d} (expected 0)")
short = int((sub["TargetR1F1"].astype(str).str.split().str.len() < 3).sum())
audit.append(f"TargetR1F1 rows with <3 words: {short}")

ok = (len(sub) == 2618 and (sub["ID"] == sample["ID"]).all() and diff_llm == 0)
audit.append("AUDIT PASSED" if ok else "AUDIT FAILED")
print("\n".join(audit))
if not ok:
    sys.exit(1)

SUBS.mkdir(exist_ok=True)
out = SUBS / "submission_stage1_dense_copy.csv"
sub.to_csv(out, index=False)
print(f"\nwrote {out}")
print("expected (val-projected): weighted R1 0.5213 -> ~0.586, RL 0.4274 -> ~0.501")
print("LB projection (0.37/0.37/0.26 weights): ~0.519 -> ~0.57")

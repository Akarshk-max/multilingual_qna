"""
Build the RAFT judge-rebuild submission (one variable vs the current best).

Base = submission_aka_gha_ranker.csv (LB 0.594718).
Change = English TargetLLM column <- RAFT test predictions (1462 English rows).
Kept byte-identical = TargetR1F1, TargetRLF1 (all rows) + non-English TargetLLM.
=> ROUGE components must come back unchanged; the Judge delta reads off the LB.

Light cleanup on RAFT answers: if an answer does not end in sentence-ending
punctuation (the max_new_tokens runaways got cut mid-sentence), trim it back to
its last complete sentence so a half-finished ramble doesn't hurt the judge.
"""
import re
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BEST = ROOT / "submissions" / "submission_aka_gha_ranker.csv"
RAFT = ROOT / "stage2_raft_build" / "english_raft_output" / "test_predictions_raft.csv"
DEST = ROOT / "submissions" / "submission_raft_judge.csv"

_END = re.compile(r"[.!?][\"')\]]?\s*$")
_LASTSENT = re.compile(r"^.*[.!?][\"')\]]?", re.DOTALL)


def clean(text):
    t = str(text).strip()
    if not t or _END.search(t):
        return t  # already ends cleanly
    m = _LASTSENT.match(t)  # cut back to last complete sentence
    if m and len(m.group(0)) >= 0.4 * len(t):  # don't gut very short answers
        return m.group(0).strip()
    return t


best = pd.read_csv(BEST)
raft = pd.read_csv(RAFT)

assert list(best.columns) == ["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"], best.columns
orig_ids = best["ID"].tolist()

raft["clean"] = raft["prediction"].map(clean)
n_trimmed = (raft["clean"].str.len() < raft["prediction"].astype(str).str.strip().str.len()).sum()
raft_map = dict(zip(raft["ID"], raft["clean"]))

out = best.copy()
mask = out["ID"].isin(raft_map)
out.loc[mask, "TargetLLM"] = out.loc[mask, "ID"].map(raft_map)

# ---- audit ----
assert len(out) == 2618, f"row count {len(out)}"
assert out["ID"].tolist() == orig_ids, "ID order changed"
assert out["TargetR1F1"].equals(best["TargetR1F1"]), "TargetR1F1 changed (must be identical)"
assert out["TargetRLF1"].equals(best["TargetRLF1"]), "TargetRLF1 changed (must be identical)"
non_eng = ~out["ID"].isin(raft_map)
assert out.loc[non_eng, "TargetLLM"].equals(best.loc[non_eng, "TargetLLM"]), "non-English TargetLLM changed"
empties = (out["TargetLLM"].fillna("").str.strip() == "").sum()
assert empties == 0, f"{empties} empty TargetLLM cells"

n_eng = int(mask.sum())
n_changed = int((out.loc[mask, "TargetLLM"].values != best.loc[mask, "TargetLLM"].values).sum())
out.to_csv(DEST, index=False)

print(f"WROTE {DEST.name}")
print(f"  rows                : {len(out)}")
print(f"  English rows swapped : {n_eng}  (TargetLLM <- RAFT)")
print(f"  actually changed     : {n_changed}")
print(f"  answers trimmed      : {n_trimmed}  (cut mid-sentence runaways)")
print(f"  ROUGE cols vs best   : byte-identical (asserted)")
print(f"  non-Eng TargetLLM    : byte-identical (asserted)")
print(f"  empty cells          : 0 (asserted)")
print("  => one-variable change: English TargetLLM only. Judge delta reads off the LB.")

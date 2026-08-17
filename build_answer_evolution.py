"""
Build a per-question comparison of how the submitted ANSWER evolved across the
project's submission lineage:

  14B model  ->  char-copy retrieval  ->  dense retrieval  ->  learned ranker
             ->  translation pivots (Lug/Aka)  ->  English RAFT fine-tune

We track the TargetR1F1 column (the ROUGE answer) because that is the cell that
actually changed stage to stage. TargetLLM (the judge column) stayed = the 14B
answer through every retrieval stage, so it is shown once as the "model era"
answer. RAFT is the newest candidate (English test rows only; never shipped).

Pure-CPU pandas. Output: submissions/answer_evolution_comparison.csv
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (column_label, file_path)  -- ordered by LB score (chronological pipeline)
STAGES = [
    ("s1_14B_model_0.4256",   "submissions/submission_merged_AQ14B+sunbird-lug.csv"),
    ("s2_char_copy_0.5192",   "stage0_retrieval/outputs/outputs/outputs/submission_stage0_retrieval.csv"),
    ("s3_dense_copy_0.5743",  "submissions/submission_stage1_dense_copy.csv"),
    ("s4_ranker_0.5831",      "submissions/submission_stage1b_ranker.csv"),
    ("s5_lug_pivot_0.5911",   "submissions/submission_lug_pivot.csv"),
    ("s6_aka_ranker_0.5947",  "submissions/submission_aka_gha_ranker.csv"),
]
RAFT_FILE = "stage2_raft_build/english_raft_output/test_predictions_raft.csv"
TEST_FILE = "src/data/Test.csv"

# --- base frame: question + subset, in test ID order -------------------------
test = pd.read_csv(ROOT / TEST_FILE)
out = test.rename(columns={"input": "question"})[["ID", "subset", "question"]].copy()

# --- one TargetR1F1 column per stage -----------------------------------------
for label, rel in STAGES:
    df = pd.read_csv(ROOT / rel)[["ID", "TargetR1F1"]].rename(columns={"TargetR1F1": label})
    out = out.merge(df, on="ID", how="left")

# --- RAFT prediction (English rows only) -------------------------------------
raft = pd.read_csv(ROOT / RAFT_FILE)[["ID", "prediction"]].rename(
    columns={"prediction": "s7_raft_english_UNSHIPPED"})
out = out.merge(raft, on="ID", how="left")

stage_cols = [lbl for lbl, _ in STAGES] + ["s7_raft_english_UNSHIPPED"]

# --- how many distinct answers did this question pass through? ----------------
def n_distinct(row):
    vals = [str(row[c]).strip() for c in stage_cols if pd.notna(row[c]) and str(row[c]).strip()]
    return len(set(vals))

out["n_distinct_answers"] = out.apply(n_distinct, axis=1)
# word count of the latest shipped answer, to spot length blowups vs RAFT
out["aka_ranker_words"] = out["s6_aka_ranker_0.5947"].fillna("").str.split().apply(len)
out["raft_words"] = out["s7_raft_english_UNSHIPPED"].fillna("").str.split().apply(len)

# browsable order: subset, then most-evolved first
out = out.sort_values(["subset", "n_distinct_answers"], ascending=[True, False]).reset_index(drop=True)

dest = ROOT / "submissions" / "answer_evolution_comparison.csv"
out.to_csv(dest, index=False, encoding="utf-8-sig")  # BOM so Excel shows Amharic/Akan

print(f"WROTE {dest}  ({len(out)} rows, {len(out.columns)} cols)")
print("\ncolumns:", list(out.columns))
print("\nrows per subset:")
print(out.groupby("subset").size().to_string())
print("\ndistinct-answer distribution (how many stages produced a different answer):")
print(out["n_distinct_answers"].value_counts().sort_index().to_string())
print(f"\nRAFT English rows with a prediction: {out['s7_raft_english_UNSHIPPED'].notna().sum()}")
print("\nmedian words  aka_ranker vs raft (English subsets):")
eng = out[out["subset"].str.startswith("Eng_")]
print(eng.groupby("subset")[["aka_ranker_words", "raft_words"]].median().to_string())

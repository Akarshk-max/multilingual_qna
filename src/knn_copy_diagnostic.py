# kNN-copy diagnostic: is "retrieve nearest train question, copy its answer"
# competitive with the fine-tuned models on val ROUGE?
# Retrieval = char 3-5gram TF-IDF (language-agnostic, no model coverage needed), per subset.
# Scoring = official rouge_score default tokenizer (matches the LB).
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

train = pd.read_csv("src/data/Train.csv")
val = pd.read_csv("src/data/Val.csv")

scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

rows = []
for subset in sorted(train["subset"].unique()):
    tr = train[train["subset"] == subset].reset_index(drop=True)
    va = val[val["subset"] == subset].reset_index(drop=True)
    if len(va) == 0:
        continue

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    Xtr = vec.fit_transform(tr["input"].fillna(""))
    Xva = vec.transform(va["input"].fillna(""))

    sims = cosine_similarity(Xva, Xtr)
    top1 = sims.argmax(axis=1)
    top1_sim = sims.max(axis=1)

    r1s, rls = [], []
    for i, j in enumerate(top1):
        ref = str(va.loc[i, "output"])
        hyp = str(tr.loc[j, "output"])
        sc = scorer.score(ref, hyp)
        r1s.append(sc["rouge1"].fmeasure)
        rls.append(sc["rougeL"].fmeasure)

    rows.append({
        "subset": subset,
        "n_val": len(va),
        "copy_R1": np.mean(r1s),
        "copy_RL": np.mean(rls),
        "q_sim_median": np.median(top1_sim),
        "q_sim_p90": np.percentile(top1_sim, 90),
        "near_dup_q_pct": float((top1_sim > 0.9).mean()),  # near-duplicate question rate
    })

out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print()
print("copy_R1 weighted mean:", f"{np.average(out['copy_R1'], weights=out['n_val']):.4f}")

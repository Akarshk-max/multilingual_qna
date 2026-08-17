#!/usr/bin/env python
"""Local smoke test for stage1b_selection_lab.ipynb: executes the real cell code on a
subsample, with a fake embedding model (validates logic, not scores)."""
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent

# fake sentence_transformers so cell 4 doesn't encode 18k answers on CPU
fake_st = types.ModuleType("sentence_transformers")

class FakeModel:
    max_seq_length = 512
    def __init__(self, *a, **k): pass
    def encode(self, texts, **k):
        rng = np.random.default_rng(0)
        E = rng.normal(size=(len(texts), 32)).astype(np.float32)
        return E / np.linalg.norm(E, axis=1, keepdims=True)

fake_st.SentenceTransformer = FakeModel
sys.modules["sentence_transformers"] = fake_st

nb = json.load(open(HERE / "stage1b_selection_lab.ipynb", encoding="utf-8"))
cells = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
ns = {}
tmp = tempfile.mkdtemp()

# cell 1 (skip the pip install line), then patch paths
src1 = "\n".join(l for l in cells[0].splitlines() if "subprocess.run" not in l)
exec(src1, ns)
ns["OUT"] = tmp
data = PROJ / "stage0_retrieval" / "data"
s1 = PROJ / "stage1_hybrid" / "outputs"
ns["find"] = lambda f: str((data / f) if (data / f).exists() else (s1 / f))

# cell 2, then subsample to 60 queries per subset per split
exec(cells[1], ns)
for split in ns["nb"]:
    df = ns["nb"][split]
    keep = df.groupby("subset")["query_ID"].apply(lambda x: x.drop_duplicates().head(60))
    ns["nb"][split] = df[df["query_ID"].isin(set(keep))].copy()
    print(f"subsampled {split}: {ns['nb'][split]['query_ID'].nunique()} queries")

for i, cell in enumerate(cells[2:], start=3):
    print(f"--- exec cell {i} ---")
    exec(cell, ns)

dec = json.load(open(Path(tmp) / "selection_decisions.json"))
sel = __import__("pandas").read_csv(Path(tmp) / "test_selected.csv")
assert set(sel["column"]) == {"TargetR1F1", "TargetRLF1"}
assert sel.groupby("column")["query_ID"].nunique().nunique() == 1
print("\nSMOKE PASSED — decisions:", {k: v["winner"] for k, v in dec.items() if isinstance(v, dict) and "winner" in v})

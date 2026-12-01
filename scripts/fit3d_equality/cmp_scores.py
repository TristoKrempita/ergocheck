"""Frame-by-frame comparison of two dumps of per-frame scores (ref vs new): every angle within tol, REBA identical."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

a, b = Path(sys.argv[1]), Path(sys.argv[2])
tol = 0.05
tot_frames = 0
worst = 0.0
bad_reba = 0
rows = []
for fa in sorted(a.glob("*.parquet")):
    fb = b / fa.name
    A, B = pd.read_parquet(fa), pd.read_parquet(fb)
    assert A.shape == B.shape and list(A.columns) == list(B.columns), fa.name
    num = [c for c in A.columns if pd.api.types.is_float_dtype(A[c])]
    nan_mismatch = int(sum((A[c].isna() != B[c].isna()).sum() for c in A.columns))
    d = {c: float(np.nanmax(np.abs(A[c].to_numpy(float) - B[c].to_numpy(float)))) if A[c].notna().any() else 0.0 for c in num}
    ang_cols = [c for c in num if "reba" not in c.lower() and "score" not in c.lower()]
    ang_max = max([d[c] for c in ang_cols] or [0.0])
    nonnum = [c for c in A.columns if c not in num]
    ne = int(sum((A[c].to_numpy() != B[c].to_numpy()).sum() for c in nonnum if A[c].dtype != object)
             + sum((A[c].astype(str).to_numpy() != B[c].astype(str).to_numpy()).sum() for c in nonnum if A[c].dtype == object))
    reba_cols = [c for c in A.columns if "reba" in c.lower() or c.lower().endswith("score") or "risk" in c.lower()]
    rb = int(sum((A[c].fillna(-999).astype(str).to_numpy() != B[c].fillna(-999).astype(str).to_numpy()).sum() for c in reba_cols))
    worst = max(worst, ang_max)
    bad_reba += rb
    tot_frames += len(A)
    rows.append((fa.name.split(".")[0], len(A), ang_max, rb, nan_mismatch, ne))
print(f"{'clip':50s} frames  max|angle diff| deg  reba-diff  nan-mismatch  nonfloat-diff")
for r in rows:
    print(f"{r[0]:50s} {r[1]:6d} {r[2]:14.2e} {r[3]:10d} {r[4]:12d} {r[5]:12d}")
print(f"TOTAL frames={tot_frames} worst angle diff={worst:.3e} deg  reba mismatches={bad_reba}  (tol {tol} deg)")
print("columns:", list(A.columns))

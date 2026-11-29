import sys, warnings, pandas as pd, numpy as np
warnings.filterwarnings("ignore")
from ergocheck.plausibility import apply_plausibility, Params
run = sys.argv[1]; aspect = float(sys.argv[2])
raw = pd.read_parquet(run + "/landmarks.parquet")
res = apply_plausibility(raw, aspect)
print(res.flags.kind.value_counts())
print(len(res.events), "events")
for e in res.events[:40]:
    print(e["start_frame"], e["end_frame"], e["part"], e["kind"], e["reason"])
res.df.to_parquet(run + "/corrected.parquet")

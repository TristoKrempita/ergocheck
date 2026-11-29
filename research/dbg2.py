import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.argv = ["x", "research_out/base/20261129_ergo_reba_36a6e62a"]
import importlib.util
spec = importlib.util.spec_from_file_location("m", "research/metrics.py")
src = open("research/metrics.py").read().replace("\nmain()\n", "\n")
ns = {}
exec(compile(src, "metrics", "exec"), ns)
r = sys.argv[1]
raw = pd.read_parquet(r + "/landmarks.parquet")
cor = pd.read_parquet(r + "/corrected.parquet")
for tag, d in (("raw", raw), ("plaus", cor)):
    m = ns["glitch_metrics"](d, 0.5625)["glitch_mask"]
    fr = np.nonzero(m)[0]
    print(tag, list(fr))

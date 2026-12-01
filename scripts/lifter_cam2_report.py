"""J6d: summarise the per-frame dumps of lifter_cam2_diag.py: coverage and its causes, component scores and bias,
on all scored frames and on the frames both models score. python scripts/lifter_cam2_report.py <diag_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = Path(sys.argv[1])
dfs = {}
for p in sorted(d.glob("*.parquet")):
    m = p.name.split("__")[0]
    dfs.setdefault(m, []).append(pd.read_parquet(p))
dfs = {m: pd.concat(v, ignore_index=True) for m, v in dfs.items()}
models = [m for m in ["hybrid_fit", "v2", "v3s1", "v3s2", "v3s3"] if m in dfs]
key = ["clip", "frame_idx"]
n_total = len(dfs["hybrid_fit"])
print(f"frames {n_total}")

print("\n## coverage")
for m in models:
    x = dfs[m]
    s = f"{m}: scored {x['scored'].mean()*100:.1f}%"
    if "trunk_reason" in x:
        s += "  unscored reasons: " + ", ".join(f"{k} {v}" for k, v in x.loc[~x.scored, "trunk_reason"].value_counts().items())
        s += f"  (trunk_reason ok but unscored: {int(((x.trunk_reason=='ok') & ~x.scored).sum())})"
    print(s)

sc = {m: dfs[m].set_index(key) for m in models}
common = sc["hybrid_fit"].index[sc["hybrid_fit"].scored]
for m in models[1:]:
    common = common.intersection(sc[m].index[sc[m].scored])
print(f"\nframes scored by all models: {len(common)} ({len(common)/n_total*100:.1f}%)")

COMP = ["neck", "trunk", "legs", "upper_arm", "lower_arm", "wrist"]
GTC = {"neck": "gt_neck_s", "trunk": "gt_trunk_s", "legs": "gt_legs_s", "upper_arm": "gt_ua_s", "lower_arm": "gt_la_s", "wrist": "gt_wr_s"}


def stats(x, label):
    x = x[x["gt_final"].notna() & x["reba_final"].notna()]
    e = x["reba_final"] - x["gt_final"]
    out = {"model": label, "n": len(x), "bias": e.mean(), "mae": e.abs().mean(), "exact": (e == 0).mean() * 100}
    for c in COMP:
        out[f"b_{c}"] = (x[f"{c}_score"] - x[GTC[c]]).mean()
    out["b_A"] = (x["score_a"] - x["gt_a"]).mean()
    out["b_B"] = (x["score_b"] - x["gt_b"]).mean()
    return out


def table(title, sel):
    print("\n## " + title)
    rows = [stats(sc[m].loc[sel(m)].reset_index() if sel(m) is not None else sc[m].reset_index(), m) for m in models]
    print(pd.DataFrame(rows).round(2).to_string(index=False))


table("all scored frames of each model (component bias = mean(pred sub-score - GT sub-score))", lambda m: sc[m].index[sc[m].scored])
table("frames scored by every model", lambda m: common)
# frames only hybrid_fit scores (dropped by v3s1)
a = sc["hybrid_fit"].index[sc["hybrid_fit"].scored].difference(sc["v3s1"].index[sc["v3s1"].scored])
b = sc["v3s1"].index[sc["v3s1"].scored].difference(sc["hybrid_fit"].index[sc["hybrid_fit"].scored])
print(f"\nscored by hybrid_fit only: {len(a)}, by v3s1 only: {len(b)}")
for lab, idx, mm in (("hybrid_fit only (v3s1 drops them)", a, "hybrid_fit"), ("v3s1 only", b, "v3s1")):
    x = sc[mm].loc[idx].reset_index()
    print(lab, stats(x, mm))
print("\nGT of the frames v3s1 drops vs the rest (hybrid_fit scored): mean GT trunk / reba")
x = sc["hybrid_fit"].loc[a]; y = sc["hybrid_fit"].loc[common]
print("dropped:", round(x.gt_trunk.mean(), 1), round(x.gt_final.mean(), 2), " common:", round(y.gt_trunk.mean(), 1), round(y.gt_final.mean(), 2))
print("trunk_raw of v3s1 on the dropped frames:")
z = dfs["v3s1"].set_index(key).loc[dfs["v3s1"].set_index(key).index.intersection(a)]
print(z["trunk_reason"].value_counts().to_dict())
# angle-level on common frames
print("\n## angle MAE / bias on common frames (pred - gt, deg)")
rows = []
for m in models:
    x = sc[m].loc[common]
    r = {"model": m}
    for pj, gj in (("trunk", "gt_trunk"), ("neck", "gt_neck"), ("upper_arm", "gt_ua"), ("lower_arm", "gt_la"), ("knee", "gt_knee")):
        e = x[f"angle_{pj}_deg"] - x[gj]
        r[f"{pj} mae"] = e.abs().mean(); r[f"{pj} bias"] = e.mean()
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string(index=False))
# kappa on all scored frames / common frames (same definition as the bench, level = risk level of the score)
from ergocheck.bench.metrics import weighted_kappa

LV = {"NEGLIGIBLE": 1, "LOW": 2, "MEDIUM": 3, "HIGH": 4, "VERY_HIGH": 5}


def lvl(f):
    return np.select([f <= 1, f <= 3, f <= 7, f <= 10], [1, 2, 3, 4], 5)


print("## REBA level kappa (linear) vs GT-angle REBA, and bias")
rows = []
for m in models:
    r = {"model": m}
    for lab, idx in (("scored", sc[m].index[sc[m].scored]), ("common", common)):
        x = sc[m].loc[idx]
        x = x[x.gt_final.notna()]
        r[f"kappa {lab}"] = weighted_kappa(lvl(x.reba_final.to_numpy()), lvl(x.gt_final.to_numpy()), labels=[1, 2, 3, 4, 5], weights="linear")
        r[f"bias {lab}"] = (x.reba_final - x.gt_final).mean()
    rows.append(r)
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("## why the trunk is NaN: landmark visibility of the four torso joints on unscored frames")
for m in ("hybrid_fit", "v2", "v3s1"):
    x = dfs[m]
    if "lm_vis_trunk" not in x:
        continue
    print(m, "vis scored %.2f unscored %.2f" % (x.loc[x.scored, "lm_vis_trunk"].mean(), x.loc[~x.scored, "lm_vis_trunk"].mean()))
# frames dropped by v3 but scored by v2: who are they
v2s = sc["v2"].index[sc["v2"].scored]; v3s = sc["v3s1"].index[sc["v3s1"].scored]
dd = v2s.difference(v3s)
x = dfs["v2"].set_index(key).loc[dd]
print("scored by v2, dropped by v3s1:", len(dd), "GT trunk %.1f GT reba %.2f vis %.2f" % (x.gt_trunk.mean(), x.gt_final.mean(), x.lm_vis_trunk.mean()))
# per clip coverage
print("## coverage per clip (%)")
cov = pd.DataFrame({m: dfs[m].groupby("clip")["scored"].mean() * 100 for m in models}).round(1)
cov.index = [c.split(".")[0].replace("Participant_", "P").replace("_Setup_", "") for c in cov.index]
print(cov.to_string())

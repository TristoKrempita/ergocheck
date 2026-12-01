"""Markdown table of bench runs (J6d): angle MAE, gross errors, REBA agreement and coverage per camera and model.

Each argument is ``"<camera>|<model>=<run_dir>[,<run_dir>...]@<pipeline>"``. A run dir is a ``bench_runs/<name>``
folder holding ``results.json`` (``python -m ergocheck.bench run ...``); the pipeline is the suffix of the key in
``results.json["runs"]`` (e.g. ``plaus_lifter_fit``, ``plaus_hybrid_fit``). With several dirs (seeds) every cell is
mean +/- sample sd over them. Columns: MAE in deg of trunk / upper arm / elbow (``lower_arm``) / knee, the share of
frames with |error| > 45 deg (gross45, %), linear-weighted REBA kappa, REBA score bias (points), exact score match
(%) and the share of frames that got a score (coverage, %).

    python scripts/comfi_table.py \
        "cam0|hybrid_fit=bench_runs/v2-cam0@plaus_hybrid_fit" \
        "cam0|v3 (3 seeds)=bench_runs/v3s1-cam0,bench_runs/v3s2-cam0,bench_runs/v3s3-cam0@plaus_lifter_fit"
"""
import json
import sys
from pathlib import Path

import numpy as np

JOINTS = ["trunk", "upper_arm", "lower_arm", "knee"]
HEADER = ["camera", "model", "trunk", "upper arm", "elbow", "knee", "gross45 trunk", "gross45 UA", "gross45 elbow",
          "gross45 knee", "REBA kappa", "REBA bias", "exact %", "coverage %"]
# (number of decimals) of the 12 value columns, in the order returned by `metrics`
DECIMALS = [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 0, 1]


def metrics(run_dir, pipeline):
    """The 12 value columns of one run, in the order of HEADER[2:]."""
    res = json.loads((Path(run_dir) / "results.json").read_text())
    key = next(k for k in res["runs"] if k.endswith("/" + pipeline))
    e = res["runs"][key]
    mae = [e["joints"][j]["mae"] for j in JOINTS]
    gross = [100 * e["joints"][j]["gross45"] for j in JOINTS]
    r = e["reba"]
    return mae + gross + [r["kappa_lin"], r["score_bias"], 100 * r["score_exact"], 100 * e["coverage"]["scored_frac"]]


def cell(values, decimals):
    v = np.asarray(values, float)
    if len(v) == 1:
        return f"{v[0]:.{decimals}f}"
    return f"{v.mean():.{decimals}f} +/- {v.std(ddof=1):.{decimals}f}"


def main(args):
    if not args:
        sys.exit(__doc__)
    print("| " + " | ".join(HEADER) + " |")
    print("|" + "---|" * len(HEADER))
    for a in args:
        label, rest = a.split("=", 1)
        dirs, pipeline = rest.rsplit("@", 1)
        runs = np.array([metrics(d, pipeline) for d in dirs.split(",")])
        camera, model = label.split("|")
        cells = [cell(runs[:, i], DECIMALS[i]) for i in range(len(DECIMALS))]
        print(f"| {camera} | {model} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])

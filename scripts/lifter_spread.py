"""Mean +/- spread over several bench runs (one per seed / checkpoint) of the same model group.

    python scripts/lifter_spread.py [--pipeline plaus_lifter] "<set>|<model>=<run dir>[,<run dir>...]" ...

Each run dir holds results.json (`python -m ergocheck.bench run`). One row per `<set>|<model>`: MAE (deg) of
trunk / neck / upper arm / elbow, gross45 (% |err| > 45 deg) of the upper arm, frontal-view upper-arm MAE, REBA
linear kappa and score bias; each as mean +/- sample sd over the runs (just the value when there is one run).
A baseline without a seed (hybrid_fit) is simply a group with one run. `--pipeline` can be given as
`pipe@model` inside the group name via `<set>|<model>@<pipeline>=...`.
"""
import json
import sys
from pathlib import Path

import numpy as np

COLS = [("trunk", "mae", "trunk"), ("neck", "mae", "neck"), ("upper arm", "mae", "upper_arm"),
        ("elbow", "mae", "lower_arm")]


def cell(vals, d=1):
    v = [x for x in vals if x is not None]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.{d}f}"
    return f"{np.mean(v):.{d}f} +/- {np.std(v, ddof=1):.{d}f}"


def metrics(path: Path, pipeline: str) -> dict:
    res = json.loads((path / "results.json").read_text())
    key = next(k for k in res["runs"] if k.endswith("/" + pipeline))
    e = res["runs"][key]
    m = {name: e["joints"][j]["mae"] for name, _, j in COLS}
    ua = e["joints"]["upper_arm"]
    m["gross_ua"] = None if ua.get("gross45") is None else 100 * ua["gross45"]
    m["gross_neck"] = None if e["joints"]["neck"].get("gross45") is None else 100 * e["joints"]["neck"]["gross45"]
    fr = e["strata"]["view"].get("upper_arm", {}).get("frontal (0-30)", {})
    m["frontal_ua"] = fr.get("mae")
    m["kappa"] = e["reba"]["kappa_lin"]
    m["bias"] = e["reba"]["score_bias"]
    m["cov"] = e["coverage"]["frames"] if isinstance(e.get("coverage"), dict) and "frames" in e["coverage"] else None
    return m


def main(argv):
    pipeline = "plaus_lifter"
    groups = []
    i = 0
    while i < len(argv):
        if argv[i] == "--pipeline":
            pipeline = argv[i + 1]
            i += 2
            continue
        groups.append(argv[i])
        i += 1
    print("| set | model | trunk | neck | upper arm | elbow | upper arm gross45 % | neck gross45 % | frontal upper arm | REBA kappa | REBA bias | runs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in groups:
        label, dirs = g.split("=", 1)
        sset, model = label.split("|", 1)
        pipe = pipeline
        if "@" in model:
            model, pipe = model.split("@", 1)
        ms = [metrics(Path(d), pipe) for d in dirs.split(",")]
        row = [cell([m[n] for m in ms]) for n, _, _ in COLS]
        row += [cell([m["gross_ua"] for m in ms]), cell([m["gross_neck"] for m in ms]),
                cell([m["frontal_ua"] for m in ms]), cell([m["kappa"] for m in ms], 2), cell([m["bias"] for m in ms], 2)]
        print(f"| {sset} | {model} | " + " | ".join(row) + f" | {len(ms)} |")


if __name__ == "__main__":
    main(sys.argv[1:])

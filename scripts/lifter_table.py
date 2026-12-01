"""Markdown comparison table from bench results.json files.

    python scripts/lifter_table.py <label>=<run dir> ... [--pipelines a,b,c]

Each run dir holds results.json written by `python -m ergocheck.bench run`; every pipeline found (or the
selected ones) becomes rows. Numbers: MAE (deg), gross = share of frames with |error| > 45 deg, frontal upper
arm MAE (view 0-30), REBA bias and linear-weighted kappa (simple reference and full reference).
"""
import json
import sys
from pathlib import Path

JOINTS = ["trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee"]


def f(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


def main(argv):
    pipes = None
    runs = []
    i = 0
    while i < len(argv):
        if argv[i] == "--pipelines":
            pipes = argv[i + 1].split(",")
            i += 2
            continue
        label, path = argv[i].split("=", 1)
        runs.append((label, json.loads((Path(path) / "results.json").read_text())))
        i += 1
    for title, getter, cols in (
        ("MAE (deg), all scored frames", lambda j: j["mae"], JOINTS),
        ("Gross error rate (|err| > 45 deg, % of paired frames)", lambda j: None if j.get("gross45") is None else 100 * j["gross45"], JOINTS),
    ):
        print(f"\n### {title}\n")
        print("| set | pipeline | " + " | ".join(cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for label, res in runs:
            for key, e in res["runs"].items():
                pl = key.split("/", 1)[1]
                if pipes and pl not in pipes:
                    continue
                print(f"| {label} | {pl} | " + " | ".join(f(getter(e["joints"][c])) if c in e["joints"] else "-" for c in cols) + " |")
    print("\n### Upper arm, frontal view only (view 0-30 deg): MAE / n\n")
    print("| set | pipeline | frontal MAE | n | oblique MAE | side MAE |")
    print("|---|---|---|---|---|---|")
    for label, res in runs:
        for key, e in res["runs"].items():
            pl = key.split("/", 1)[1]
            if pipes and pl not in pipes:
                continue
            v = e["strata"]["view"].get("upper_arm", {})
            g = lambda k: v.get(k, {})
            print(f"| {label} | {pl} | {f(g('frontal (0-30)').get('mae'))} | {g('frontal (0-30)').get('n', '-')} | "
                  f"{f(g('oblique (30-60)').get('mae'))} | {f(g('side (60-90)').get('mae'))} |")
    print("\n### REBA vs engine on GT angles (frame level)\n")
    print("| set | pipeline | scored | bias | exact % | kappa lin | full-ref bias | full-ref kappa lin |")
    print("|---|---|---|---|---|---|---|---|")
    for label, res in runs:
        for key, e in res["runs"].items():
            pl = key.split("/", 1)[1]
            if pipes and pl not in pipes:
                continue
            r, rf = e.get("reba", {}), e.get("reba_full", {})
            print(f"| {label} | {pl} | {r.get('n', '-')} | {f(r.get('score_bias'), 2)} | "
                  f"{f(None if r.get('score_exact') is None else 100 * r['score_exact'], 0)} | {f(r.get('kappa_lin'), 2)} | "
                  f"{f(rf.get('score_bias'), 2)} | {f(rf.get('kappa_lin'), 2)} |")
    print("\n### Coverage (scored frames / frames)\n")
    print("| set | pipeline | scored % |")
    print("|---|---|---|")
    for label, res in runs:
        for key, e in res["runs"].items():
            pl = key.split("/", 1)[1]
            if pipes and pl not in pipes:
                continue
            print(f"| {label} | {pl} | {100 * e['coverage']['scored_frac']:.0f} |")


if __name__ == "__main__":
    main(sys.argv[1:])

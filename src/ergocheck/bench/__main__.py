"""`python -m ergocheck.bench <command>` -- accuracy benchmark for the ergocheck analysis.

  run      score pipelines against ground truth, write results.json + report.md
  compare  diff two result folders
  fetch    download an evaluation subset of AndyData-lab-onePerson or COMFI (both CC BY 4.0)
  annotate export frames for hand labelling / show the stored hand-label summary
  budget   REBA error budget (J8): which component drives the frame-level REBA disagreement (see bench/budget.py)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _run(a) -> int:
    from ergocheck.bench import report, suite

    if a.dataset == "all":
        names = suite.EXTERNAL_DATASETS if a.suite == "ext2" else suite.DATASETS
    else:
        names = a.dataset.split(",")
    pipelines = a.pipelines.split(",") if a.pipelines else None
    subset = suite.resolve_subset(a.suite, a.subset)
    res = suite.run_suite(names, subset, pipelines, a.pose.split(","), name=a.name or "run", camera=a.camera)
    out = Path(a.out) / (a.name or "run")
    suite.write_results(res, out)
    print(f"wrote {out / 'results.json'} and {out / 'report.md'}")
    if not a.quiet:
        print(report.render_report(res))
    return 0


def _compare(a) -> int:
    from ergocheck.bench import report, suite

    ra, rb = suite.load_results(Path(a.run_a)), suite.load_results(Path(a.run_b))
    md = report.render_compare(ra, rb, a.a_pipeline, a.b_pipeline)
    if a.out:
        Path(a.out).write_text(md)
    print(md)
    return 0


def _fetch(a) -> int:
    if a.subset == "ext2":
        from ergocheck.bench import comfi
        comfi.fetch(a.subset)
        return 0
    from ergocheck.bench import andy

    andy.fetch(a.subset)
    return 0


def _sync(a) -> int:
    from ergocheck.bench import suite

    if a.subset == "ext2":
        suite.sync_check_comfi(a.subset)
        return 0
    suite.sync_subset(a.subset)
    return 0


def _annotate(a) -> int:
    from ergocheck.bench import handlabel

    if a.action == "export":
        handlabel.export_frames(Path(a.video), Path(a.out), a.n)
    else:
        handlabel.summary()
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(prog="python -m ergocheck.bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the benchmark")
    r.add_argument("--dataset", default="all", help="synthetic | andy | hand | all (comma list)")
    r.add_argument("--subset", default="quick", choices=["quick", "full"])
    r.add_argument("--suite", default="tuning", choices=["tuning", "heldout", "ext2", "val"],
                   help="tuning = the clips the engine was tuned on (--subset quick|full); heldout = unseen "
                        "participants (reported separately, never pooled with tuning); ext2 = COMFI, a second "
                        "independent lab (dataset comfi, never pooled with the AndyData suites)")
    r.add_argument("--camera", default="all", choices=["all", "camera1", "camera2", "cam0", "cam4"],
                   help="restrict to one camera viewpoint (andy: camera1/camera2, comfi: cam0/cam4)")
    r.add_argument("--pipelines", default=None, help="comma list: savgol,plausibility,one_euro,raw")
    r.add_argument("--pose", default="default",
                   help="pose-pass settings, comma list of default,single,rtm,rtm2d (default = what "
                        "`ergocheck ergo` does: up to 4 people + tracking; single = one-person pass)")
    r.add_argument("--name", default=None, help="run name (folder under --out)")
    r.add_argument("--out", default="bench_runs")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(fn=_run)
    c = sub.add_parser("compare", help="compare two runs (folders or results.json)")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--out", default=None)
    c.add_argument("--a-pipeline", default=None, help="pipeline of run A to compare against (default: same as B)")
    c.add_argument("--b-pipeline", default=None, help="only compare this pipeline of run B")
    c.set_defaults(fn=_compare)
    f = sub.add_parser("fetch", help="download AndyData subset")
    f.add_argument("--subset", default="quick", choices=["quick", "full", "heldout", "ext2", "val"])
    f.set_defaults(fn=_fetch)
    sy = sub.add_parser("sync", help="estimate + store video/Xsens time offsets for a subset (andy_sync.json)")
    sy.add_argument("--subset", default="heldout", choices=["quick", "full", "heldout", "ext2", "val"])
    sy.set_defaults(fn=_sync)
    an = sub.add_parser("annotate", help="hand-label helpers")
    an.add_argument("action", choices=["export", "summary"])
    an.add_argument("--video")
    an.add_argument("--out", default="bench_labels")
    an.add_argument("--n", type=int, default=30)
    an.set_defaults(fn=_annotate)
    b = sub.add_parser("budget", help="REBA error budget: per-component substitution of GT into the engine's REBA")
    b.add_argument("rest", nargs=argparse.REMAINDER, help="arguments of ergocheck.bench.budget (--suite, --camera, ...)")
    b.set_defaults(fn=lambda a: __import__("ergocheck.bench.budget", fromlist=["main"]).main(a.rest))
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

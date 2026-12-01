# Needs fit3d_ref.py next to this file: git show <base-commit>:src/ergocheck/fit3d.py > fit3d_ref.py
"""Run `ergocheck.bench run` (argv after '--') with either the reference or the current fit3d, and dump the
per-frame scores of every clip so two runs can be compared frame by frame.

usage: suite_dump.py <ref|new> <outdir> -- <bench run args>
"""
import importlib.util
import sys
from pathlib import Path

mode, outdir = sys.argv[1], Path(sys.argv[2])
args = sys.argv[sys.argv.index("--") + 1:]
outdir.mkdir(parents=True, exist_ok=True)
if mode == "ref":
    spec = importlib.util.spec_from_file_location("ergocheck.fit3d", str(Path(__file__).with_name("fit3d_ref.py")))
    import ergocheck
    m = importlib.util.module_from_spec(spec)
    sys.modules["ergocheck.fit3d"] = m
    spec.loader.exec_module(m)
import ergocheck.fit3d as F
print("fit3d module:", F.__file__ if hasattr(F, "__file__") else "?", flush=True)

from ergocheck.bench import runner

_orig = runner.run_clip
fit_s = {"t": 0.0}
_orig_fit = F.fit_sequence_full


def _timed_fit(*a, **k):
    import time
    t = time.time()
    r = _orig_fit(*a, **k)
    fit_s["t"] += time.time() - t
    fit_s["frames"] = fit_s.get("frames", 0) + len(r.fitted)
    return r


F.fit_sequence_full = _timed_fit


def run_clip(clip, pipeline, *a, **k):
    r = _orig(clip, pipeline, *a, **k)
    r.scores.to_parquet(outdir / f"{clip.id}.{pipeline}.parquet")
    return r


runner.run_clip = run_clip
import ergocheck.bench.suite as suite
suite.runner.run_clip = run_clip
from ergocheck.bench.__main__ import main
rc = main(["run"] + args)
print(f"FIT_TOTAL_S {fit_s['t']:.1f} over {fit_s.get('frames', 0)} frames", flush=True)
sys.exit(rc)

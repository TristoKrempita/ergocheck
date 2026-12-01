#!/bin/bash
# Bench one set of lifter weights on the five cells of research_notes/lifter-v3.md (tuning cam1, held-out cam1/cam2,
# val8524 cam1/cam2). Poses are cached, so this is the fit + scoring only.
#   scripts/run_lifter_eval.sh <tag> <weights.npz> [pipelines] [sets]
# Needs PYTHONPATH=<worktree>/src; bench_runs/<tag>-<set>/results.json is written.
set -u
tag=$1
w=$2
pipes=${3:-plaus_lifter,plaus_lifter_fit}
sets=${4:-"tuning-cam1 heldout-cam1 heldout-cam2 val-cam1 val-cam2"}
PY=C:/Users/Tristan/projects/formcheck/.venv/Scripts/python
VAL_BASE=C:/Users/Tristan/projects/datasets/val8524
for s in $sets; do
  out=bench_runs/$tag-$s
  [ -f $out/results.json ] && continue
  case $s in
    tuning-cam1) args="--suite tuning --subset full --camera camera1"; base="";;
    heldout-cam1) args="--suite heldout --camera camera1"; base="";;
    heldout-cam2) args="--suite heldout --camera camera2"; base="";;
    val-cam1) args="--suite val --camera camera1"; base=$VAL_BASE;;
    val-cam2) args="--suite val --camera camera2"; base=$VAL_BASE;;
  esac
  if [ -n "$base" ]; then export ERGOCHECK_DATASETS=$base; else unset ERGOCHECK_DATASETS; fi
  ERGOCHECK_LIFTER=$w $PY -m ergocheck.bench run --dataset andy $args --pipelines $pipes --name $tag-$s --out bench_runs --quiet 2>&1 | grep -a -v -E "INFO|^W0000|^I0000"
done

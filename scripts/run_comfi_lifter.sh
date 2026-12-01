#!/bin/bash
# J6d: COMFI (ext2) bench of lifter weights per camera. scripts/run_comfi_lifter.sh <tag> <weights.npz> <camX> [pipelines]
# Needs PYTHONPATH=<worktree>/src. Writes bench_runs/<tag>-<cam>/results.json.
tag=$1; w=$2; cam=$3; pipes=${4:-plaus_lifter_fit}
PY=C:/Users/Tristan/projects/formcheck/.venv/Scripts/python
ERGOCHECK_LIFTER=$w $PY -m ergocheck.bench run --suite ext2 --camera $cam --pipelines $pipes --name $tag-$cam --out bench_runs --quiet 2>&1 | grep -a -v -E "INFO|^W0000|^I0000"

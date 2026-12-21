#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
export PYTHONDONTWRITEBYTECODE=1
P=${PYTHON:-python3}
[ -s $D/forest_plus/snippet_predictions.csv ] || $P $D/code/post/e3_forest.py run --raw $D/raw_tess --out $D/forest_plus --routes tess || exit 1
$P $D/code/post/e3_supplement.py; echo "SUPPLEMENT_JOB_END rc=$?"

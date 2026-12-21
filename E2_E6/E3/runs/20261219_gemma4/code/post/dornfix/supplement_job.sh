#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix copy: the forest is never re-run (forest_plus/ must exist; it does not read human labels).
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
: "${DORNFIX_SUFFIX:?}"
export PYTHONDONTWRITEBYTECODE=1
P=${PYTHON:-python3}
[ -s $D/forest_plus/snippet_predictions.csv ] || exit 1
$P $D/code/post/dornfix/e3_supplement.py; echo "SUPPLEMENT_JOB_END rc=$?"

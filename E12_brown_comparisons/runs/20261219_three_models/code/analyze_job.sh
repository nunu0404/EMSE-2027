#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Analysis of run 20261219_three_models (CPU), after code/infer_job.sh ended with E12_INFER_OK. Same steps as the main
# run's analyze_job.sh (the freeze already ran at the end of the inference job), then the five-judge table.
set -uo pipefail
RUN=${REPRO_ROOT}/E12_brown_comparisons/runs/20261219_three_models
PY=${PYTHON:-python3}
cd "$RUN"
test -f raw/FROZEN.json || { echo E12_ANALYZE_JOB_FAIL no FROZEN.json; exit 1; }
"$PY" code/e12_analyze.py || { echo E12_ANALYZE_JOB_FAIL analyze; exit 1; }
"$PY" code/e12_independent_check.py | tee analysis/independent_check.log
grep -q INDEPENDENT_CHECK_OK analysis/independent_check.log || { echo E12_ANALYZE_JOB_FAIL check; exit 1; }
"$PY" code/e12_five_models.py | tee analysis/five_models.log
grep -q E12_FIVE_OK analysis/five_models.log && echo E12_ANALYZE_JOB_OK || echo E12_ANALYZE_JOB_FAIL five

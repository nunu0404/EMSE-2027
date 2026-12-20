#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU job after the main run and the E7 five-model analysis: analysis, then the independent check.
export PYTHONDONTWRITEBYTECODE=1
R=${REPRO_ROOT}/E9_self_legibility/runs/20261219_internvl3_5; PY=${PYTHON:-python3}
"$PY" $R/code/e9x_analyze.py && "$PY" $R/code/e9x_independent_check.py | tee $R/analysis/independent_check.log
grep -q E9X_ANALYZE_OK $R/analysis/validation.log && grep -q E9X_CHECK_OK $R/analysis/independent_check.log && echo "E9X_ANALYSIS_JOB_OK" || echo "E9X_ANALYSIS_JOB_FAIL"

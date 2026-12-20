#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
D=${REPRO_ROOT}/E2_E6/E2/runs/20261217_p0_unchanged
$PY $D/code/test_e2.py && $PY $D/code/e2_analyze.py --parser strict && $PY $D/code/e2_analyze.py --parser lenient && echo ANALYZE_JOB_OK

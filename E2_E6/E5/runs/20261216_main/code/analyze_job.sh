#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
D=${REPRO_ROOT}/E2_E6/E5/runs/20261216_main
$PY $D/code/e5_analyze.py --parser strict && $PY $D/code/e5_analyze.py --parser lenient && echo ANALYZE_JOB_OK

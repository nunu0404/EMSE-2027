#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Addendum A (post-hoc model extension, 24 GB container slice): same analysis code, separate output.
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
D=${REPRO_ROOT}/E2_E6/E5/runs/20261216_main
A="--raw $D/raw_ext24gb --out $D/analysis_ext24gb --models qwen3,internvl3_5"
$PY $D/code/e5_analyze.py $A --parser strict && $PY $D/code/e5_analyze.py $A --parser lenient && echo ANALYZE_EXT_JOB_OK

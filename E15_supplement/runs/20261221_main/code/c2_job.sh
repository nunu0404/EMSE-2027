#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
R=${REPRO_ROOT}/E15_supplement/runs/20261221_main
PY=${PYTHON:-python3}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
unset C12_TEST_B C12_TEST_OUT
hostname; date -u; $PY -c "import sys, numpy; print(sys.version, numpy.__version__)"
cd $R && $PY code/c2_bias.py && echo C2_JOB_OK
date -u

#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# C1: (a) inputs/check.py on the E1 paired.csv, compared with the tables in inputs/; (b, c) the separate recount
R=${REPRO_ROOT}/E15_supplement/runs/20261221_main
PY=${PYTHON:-python3}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
unset C12_TEST_B C12_TEST_OUT
hostname; date -u; $PY -c "import sys, numpy, pandas; print(sys.version, numpy.__version__, pandas.__version__)"
O=$R/analysis/C1_agreement_coverage/check_py_output; mkdir -p $O
$PY -B $R/inputs/check.py ${REPRO_ROOT}/E1_text_vs_image/results_dornfix/paired.csv $O > $O/stdout.txt 2>&1; echo "check.py exit $?"
for f in agreement.csv coverage.csv; do
  if cmp -s $R/inputs/$f $O/$f; then echo "CHECKPY_IDENTICAL $f"; else echo "CHECKPY_DIFFERENT $f"; fi
  sha256sum $R/inputs/$f $O/$f
done
cd $R && $PY code/c1_recount.py && echo C1_JOB_OK
date -u

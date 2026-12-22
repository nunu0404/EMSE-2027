#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# C3 + C4 CPU analyses; success = the *_DONE markers below.
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=${REPRO_ROOT}/E15_supplement/runs/20261221_main
cd "$R" || exit 1
echo "host=$(hostname) python=$(which ${PYTHON:-python3}) $(${PYTHON:-python3} -V 2>&1) start=$(date -u +%FT%TZ)"
${PYTHON:-python3} -c "import numpy, pandas; print('numpy', numpy.__version__, 'pandas', pandas.__version__)"
( cd "$R" && sha256sum -c logs/code_c3c4_before_run.sha256 ) || { echo "C3C4_HASH_MISMATCH"; exit 1; }
${PYTHON:-python3} code/c3_split_half_ties.py && ${PYTHON:-python3} code/c3_recount.py
echo "c3 exit=$? $(date -u +%FT%TZ)"
${PYTHON:-python3} code/c4_row_gain.py && ${PYTHON:-python3} code/c4_recount.py
echo "c4 exit=$? $(date -u +%FT%TZ)"
echo "C3C4_JOB_END"

#!/usr/bin/env bash
# E24: the three tables and their second count, from stored outputs (CPU only, no model call). Success marker: E24_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd); PY=${PYTHON:-python3}; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
cd "$RUN" || exit 1; mkdir -p logs analysis; fail=0
for s in tables check; do
  "$PY" "code/$s.py" > "logs/$s.log" 2>&1; rc=$?; echo "E24_STEP $s rc=$rc $(tail -n 1 "logs/$s.log")"
  { [ $rc -eq 0 ] && grep -qE "_OK" "logs/$s.log" && ! grep -qE "_FAIL|_DIFF" "logs/$s.log"; } || fail=1
done
[ $fail -eq 0 ] && echo E24_RUN_ALL_OK || { echo E24_RUN_ALL_FAIL; exit 1; }

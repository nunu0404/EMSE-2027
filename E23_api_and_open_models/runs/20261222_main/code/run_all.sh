#!/usr/bin/env bash
# E23: pair outcomes, their second count and the request layout, from stored outputs (CPU only, no model call). Success marker: E23_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd); PY=${PYTHON:-python3}; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
cd "$RUN" || exit 1; mkdir -p logs analysis; fail=0
for s in outcomes check layout; do
  "$PY" "code/$s.py" > "logs/$s.log" 2>&1; rc=$?; echo "E23_STEP $s rc=$rc $(tail -n 1 "logs/$s.log")"
  { [ $rc -eq 0 ] && grep -qE "_OK" "logs/$s.log" && ! grep -qE "_FAIL|_DIFF" "logs/$s.log"; } || fail=1
done
[ $fail -eq 0 ] && echo E23_RUN_ALL_OK || { echo E23_RUN_ALL_FAIL; exit 1; }

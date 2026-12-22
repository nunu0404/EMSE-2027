#!/usr/bin/env bash
# E20: every analysis and recount of this run, on the shipped inputs (CPU only, no model call). Success marker: E20_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd); PY=${PYTHON:-python3}; export PYTHONDONTWRITEBYTECODE=1
cd "$RUN" || exit 1; mkdir -p logs analysis; fail=0
for s in e20_main e20_posthoc_other_changes e20_recount e20_recount_posthoc; do
  "$PY" "code/$s.py" > "logs/$s.log" 2>&1; rc=$?; echo "E20_STEP $s rc=$rc $(tail -n 1 "logs/$s.log")"
  { [ $rc -eq 0 ] && ! grep -q "_FAIL" "logs/$s.log"; } || fail=1
done
[ $fail -eq 0 ] && echo E20_RUN_ALL_OK || { echo E20_RUN_ALL_FAIL; exit 1; }

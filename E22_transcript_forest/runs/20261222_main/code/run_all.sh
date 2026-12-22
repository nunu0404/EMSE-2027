#!/usr/bin/env bash
# E22: the final source forest applied to transcripts, and its check (CPU only, no model call). Success marker: E22_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd); PY=${PYTHON:-python3}; export PYTHONDONTWRITEBYTECODE=1
cd "$RUN" || exit 1; mkdir -p logs analysis; fail=0
for s in transcript_forest check; do
  "$PY" "code/$s.py" > "logs/$s.log" 2>&1; rc=$?; echo "E22_STEP $s rc=$rc $(tail -n 1 "logs/$s.log")"; [ $rc -eq 0 ] || fail=1
done
[ $fail -eq 0 ] && echo E22_RUN_ALL_OK || { echo E22_RUN_ALL_FAIL; exit 1; }

#!/usr/bin/env bash
# E21: every analysis and recount of this run, on the shipped inputs (CPU only, no model call). Success marker: E21_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd); PY=${PYTHON:-python3}; export PYTHONDONTWRITEBYTECODE=1
cd "$RUN" || exit 1; mkdir -p logs analysis; fail=0
{ "$PY" code/e21_analyze.py && "$PY" code/e21_recount.py; } > logs/analysis.log 2>&1 || fail=1
grep -q "E21_ANALYSIS_OK models 5" logs/analysis.log && grep -q "E21_RECOUNT_OK" logs/analysis.log || fail=1; tail -n 1 logs/analysis.log
[ $fail -eq 0 ] && echo E21_RUN_ALL_OK || { echo E21_RUN_ALL_FAIL; exit 1; }

#!/usr/bin/env bash
# E16: every analysis and check of this run, on the shipped inputs (CPU only, no model call; needs the restored benchmark text).
# Success marker: E16_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd); PY=${PYTHON:-python3}; export PYTHONDONTWRITEBYTECODE=1
cd "$RUN" || exit 1; mkdir -p logs analysis; fail=0
step() { "$PY" "code/$1.py" > "logs/$1.log" 2>&1; local rc=$?; echo "E16_STEP $1 rc=$rc $(grep -o 'E16_[A-Z0-9_]*' "logs/$1.log" | tail -n 1)"
         [ $rc -eq 0 ] && ! grep -qE 'E16_[A-Z0-9_]*_DIFF' "logs/$1.log"; }
for s in tie_rules_e10 check_tie_rules_e10 recount compare_recount tie_rules_e1_e3 check_tie_rules_e1_e3; do step $s || fail=1; done
[ $fail -eq 0 ] && echo E16_RUN_ALL_OK || echo E16_RUN_ALL_FAIL

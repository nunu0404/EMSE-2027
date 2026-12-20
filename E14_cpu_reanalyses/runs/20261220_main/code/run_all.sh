#!/usr/bin/env bash
# E14: every analysis and independent check in one CPU run, on the shipped inputs (no model call).
# The processor probe of A10 (code/a10_probe_job.sh) is not included: it needs the Hugging Face processor files of
# each judge; its output analysis/A10/probe/ is read by a10_analyze.py.
# Success marker: E14_RUN_ALL_OK.
set -uo pipefail
RUN=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
unset E14_SMOKE_B E14_SMOKE_OUT E14_CHECK_ANALYSIS
cd "$RUN"
fail=0
for s in a01_rq4_grid a03_margin_strata check_a01_a03 a02_noise_floors a13_tie_rule check_a02_a13 \
         a04_cues a07_mechanism check_a04_a07 a05_analyze a10_analyze a11_analyze a12_analyze check_a05_a12 \
         a06_rq2b_label_arrangement a08_noise_ceiling a09_prompt_wording a14_pool_provenance check_a06_a14; do
  "$PY" "code/$s.py" > "logs/run_all_$s.log" 2>&1; rc=$?
  echo "E14_STEP $s rc=$rc $(grep -o 'E14_[A-Z0-9_]*OK' "logs/run_all_$s.log" | tail -n 1)"
  [ $rc -eq 0 ] || fail=1
done
[ $fail -eq 0 ] && echo E14_RUN_ALL_OK || echo E14_RUN_ALL_FAIL

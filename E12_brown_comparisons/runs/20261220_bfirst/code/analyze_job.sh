#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E12 run 20261220_bfirst analysis (CPU job). Usage: analyze_job.sh primary | all
#   primary: after E12B_PRIMARY_OK (condition bfirst);  all: after E12B_INFER_OK (adds the two P0+ conditions).
# Steps: e12_analyze.py per condition (checks the FROZEN record before reading the held-out decisions), independent
# recount, label vs position table. Success marker: E12B_ANALYZE_OK.
set -uo pipefail
RUN=${REPRO_ROOT}/E12_brown_comparisons/runs/20261220_bfirst
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
cd "$RUN" && sha256sum --quiet -c logs/analysis_code_before_results.sha256 || { echo "E12B_ANALYZE_FAIL analysis code changed"; exit 1; }
case "${1:?primary|all}" in primary) CONDS="bfirst" ;; all) CONDS="bfirst p0plus_afirst p0plus_bfirst" ;; esac
for c in $CONDS; do "$PY" code/e12_analyze.py "$c" | tail -12 || { echo "E12B_ANALYZE_FAIL $c"; exit 1; }
  grep -q E12_ANALYZE_OK "analysis/$c/validation.log" || { echo "E12B_ANALYZE_FAIL $c"; exit 1; }; done
"$PY" code/e12_bfirst_check.py | tee analysis/check_$1.log; grep -q E12B_CHECK_OK analysis/check_$1.log || { echo "E12B_ANALYZE_FAIL check"; exit 1; }
"$PY" code/e12_label_position.py | tee analysis/label_position_$1.log; grep -q E12B_LABEL_POSITION_OK analysis/label_position_$1.log || { echo "E12B_ANALYZE_FAIL label_position"; exit 1; }
echo "E12B_ANALYZE_OK $1 $(date -u +%FT%TZ)"

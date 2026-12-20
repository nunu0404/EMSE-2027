#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"; export REPRO_ROOT  # package root
# E1 re-scoring with corrected Dorn-Java labels (CPU only, no inference).
# usage: bash <this file> [original|corrected|both]
# Runs the copied analysis chain once per label directory:
#   original  : LABEL_DIR=labels_dorn_corrected/original -> results_dornfix_original/ (identity test)
#   corrected : LABEL_DIR=labels_dorn_corrected          -> results_dornfix/
E1=${REPRO_ROOT}/E1_text_vs_image
LBL=${REPRO_ROOT}/labels_dorn_corrected
cd "$E1"
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
WHICH=${1:-both}
echo "DORNFIX_JOB_START e1 which=$WHICH job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
"$PY" -c 'import sys,numpy,pandas,matplotlib;print("PY",sys.executable,"numpy",numpy.__version__,"pandas",pandas.__version__,"matplotlib",matplotlib.__version__)'
fail=0
run_one () {
  local tag=$1 dir=$2 out=$3
  export LABEL_DIR=$dir
  mkdir -p "$out/verification"
  echo "== $tag LABEL_DIR=$LABEL_DIR OUT=$out"
  "$PY" code/dornfix/e1_analyze.py;                    rc=$?; echo "DORNFIX_STEP $tag analyze rc=$rc"; [ $rc -eq 0 ] || fail=1
  "$PY" code/dornfix/e1_report.py;                     rc=$?; echo "DORNFIX_STEP $tag report rc=$rc"; [ $rc -eq 0 ] || fail=1
  "$PY" code/dornfix/e1_independent_check.py;          rc=$?; echo "DORNFIX_STEP $tag independent_check rc=$rc"; [ $rc -eq 0 ] || fail=1
  "$PY" code/dornfix/e1_strict_parser_sensitivity.py;  rc=$?; echo "DORNFIX_STEP $tag strict_parser rc=$rc"; [ $rc -eq 0 ] || fail=1
}
if [ "$WHICH" = original ] || [ "$WHICH" = both ]; then run_one original "$LBL/original" "$E1/results_dornfix_original"; fi
if [ "$WHICH" = corrected ] || [ "$WHICH" = both ]; then run_one corrected "$LBL" "$E1/results_dornfix"; fi
echo "DORNFIX_JOB_EXIT e1 which=$WHICH fail=$fail $(date -u +%FT%TZ)"
exit $fail

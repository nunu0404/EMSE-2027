#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# DORNFIX re-scoring of E9 (CPU only, no model call). 1) identity run on the original labels -> analysis_dornfix_original,
# independent check, comparison with analysis/; 2) corrected labels -> analysis_dornfix, independent check, cross-check of
# the Java cells with the stage-1 re-scoring. Success marker: E9_DORNFIX_JOB_OK.
export PYTHONDONTWRITEBYTECODE=1
R=${REPRO_ROOT}/E9_self_legibility/runs/20261218_main; C=$R/code/dornfix; PY=${PYTHON:-python3}
L=${REPRO_ROOT}/labels_dorn_corrected
echo "E9_DORNFIX_JOB_START job=${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
LABEL_DIR=$L/original "$PY" $C/e9_analyze.py --out analysis_dornfix_original
LABEL_DIR=$L/original "$PY" $C/e9_independent_check.py --out analysis_dornfix_original | tee $R/analysis_dornfix_original/independent_check.log
"$PY" $C/compare_identity.py $R/analysis $R/analysis_dornfix_original $R/analysis_dornfix_original/identity_comparison.json | tee $R/analysis_dornfix_original/identity_comparison.log
LABEL_DIR=$L "$PY" $C/e9_analyze.py --out analysis_dornfix
LABEL_DIR=$L "$PY" $C/e9_independent_check.py --out analysis_dornfix | tee $R/analysis_dornfix/independent_check.log
"$PY" $C/crosscheck_realigned_java.py $R/analysis_dornfix | tee $R/analysis_dornfix/crosscheck_realigned_java.log
grep -q E9_ANALYZE_OK $R/analysis_dornfix_original/validation.log && grep -q E9_CHECK_OK $R/analysis_dornfix_original/independent_check.log \
  && grep -q IDENTITY_OK $R/analysis_dornfix_original/identity_comparison.log && grep -q E9_ANALYZE_OK $R/analysis_dornfix/validation.log \
  && grep -q E9_CHECK_OK $R/analysis_dornfix/independent_check.log && grep -q OCT_CROSSCHECK_OK $R/analysis_dornfix/crosscheck_realigned_java.log \
  && echo "E9_DORNFIX_JOB_OK $(date -u +%FT%TZ)" || echo "E9_DORNFIX_JOB_FAIL $(date -u +%FT%TZ)"

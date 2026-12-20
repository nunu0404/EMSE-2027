#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# DORNFIX re-scoring of the E9 InternVL3.5-8B extension (CPU only). Run ONLY after (a) the GPU run (raw/) and
# code/analyze_job.sh (analysis/, E9X_ANALYSIS_JOB_OK) are done and (b) the E7 five-model analysis with corrected labels
# (E7_rq2_fullgrid_gemma4/runs/20261217_other_models/analysis_dornfix/condition_metrics.csv) contains InternVL3.5-8B.
# 1) identity run on the original labels -> analysis_dornfix_original, independent check, comparison with analysis/;
# 2) corrected labels -> analysis_dornfix, independent check. Success marker: E9X_DORNFIX_JOB_OK.
# Not run yet (written 2026-12-19); the Python copies were tested on stand-in data (audit/dornfix_standin_test/).
export PYTHONDONTWRITEBYTECODE=1
R=${REPRO_ROOT}/E9_self_legibility/runs/20261219_internvl3_5; C=$R/code/dornfix; PY=${PYTHON:-python3}
L=${REPRO_ROOT}/labels_dorn_corrected
CMP=${REPRO_ROOT}/E9_self_legibility/runs/20261218_main/code/dornfix/compare_identity.py
echo "E9X_DORNFIX_JOB_START job=${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
grep -q E9X_ANALYZE_OK $R/analysis/validation.log || { echo "E9X_DORNFIX_JOB_FAIL analysis/ not ready"; exit 1; }
LABEL_DIR=$L/original "$PY" $C/e9x_analyze.py --out analysis_dornfix_original
LABEL_DIR=$L/original "$PY" $C/e9x_independent_check.py --out analysis_dornfix_original | tee $R/analysis_dornfix_original/independent_check.log
"$PY" $CMP $R/analysis $R/analysis_dornfix_original $R/analysis_dornfix_original/identity_comparison.json | tee $R/analysis_dornfix_original/identity_comparison.log
LABEL_DIR=$L "$PY" $C/e9x_analyze.py --out analysis_dornfix
LABEL_DIR=$L "$PY" $C/e9x_independent_check.py --out analysis_dornfix | tee $R/analysis_dornfix/independent_check.log
grep -q E9X_ANALYZE_OK $R/analysis_dornfix_original/validation.log && grep -q E9X_CHECK_OK $R/analysis_dornfix_original/independent_check.log \
  && grep -q IDENTITY_OK $R/analysis_dornfix_original/identity_comparison.log && grep -q E9X_ANALYZE_OK $R/analysis_dornfix/validation.log \
  && grep -q E9X_CHECK_OK $R/analysis_dornfix/independent_check.log \
  && echo "E9X_DORNFIX_JOB_OK $(date -u +%FT%TZ)" || echo "E9X_DORNFIX_JOB_FAIL $(date -u +%FT%TZ)"

#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# One CPU job (amendment 1): copy on original labels -> identity test against analysis/ -> copy on corrected labels.
# Success marker: E10_DORNFIX_ALL_OK
set -uo pipefail
R=${REPRO_ROOT}/E10_glyph_vs_layout/runs/20261219_main; C=$R/code/dornfix
PY=${PYTHON:-python3}; export 
cd "$R"
echo "E10_DORNFIX_ALL_START job=${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
bash $C/analyze_job_dornfix.sh original | tee logs/dornfix_original.log
grep -q "E10_DORNFIX_JOB_OK" logs/dornfix_original.log || { echo "E10_DORNFIX_ALL_FAIL original"; exit 1; }
"$PY" $C/compare_identity.py analysis analysis_dornfix_original | tee analysis_dornfix_original/identity_test.log
grep -q IDENTITY_OK analysis_dornfix_original/identity_test.log || { echo "E10_DORNFIX_ALL_FAIL identity"; exit 1; }
bash $C/analyze_job_dornfix.sh corrected | tee logs/dornfix_corrected.log
grep -q "E10_DORNFIX_JOB_OK" logs/dornfix_corrected.log || { echo "E10_DORNFIX_ALL_FAIL corrected"; exit 1; }
echo "E10_DORNFIX_ALL_OK $(date -u +%FT%TZ)"

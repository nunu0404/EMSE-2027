#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Re-scoring with the corrected Dorn-Java labels (${REPRO_ROOT}/labels_dorn_corrected/README.md).
# CPU job after all six main units are done (like code/analyze_job.sh): analysis, then the independent check.
# usage: analyze_job_dornfix.sh corrected|original
#   corrected: LABEL_DIR=labels_dorn_corrected          -> analysis_dornfix/
#   original:  LABEL_DIR=labels_dorn_corrected/original -> analysis_dornfix_original/ (identity test: must equal
#              analysis/ of code/analyze_job.sh; compare with code/dornfix/compare_identity.py analysis analysis_dornfix_original)
#   bash code/dornfix/analyze_job_dornfix.sh corrected
# Success marker: E10_DORNFIX_JOB_OK
set -uo pipefail
R=${REPRO_ROOT}/E10_glyph_vs_layout/runs/20261219_main
PY=${PYTHON:-python3}; C=$R/code/dornfix
L=${REPRO_ROOT}/labels_dorn_corrected
case "${1:-}" in
  corrected) export LABEL_DIR=$L; SUF=_dornfix ;;
  original)  export LABEL_DIR=$L/original; SUF=_dornfix_original ;;
  *) echo "usage: analyze_job_dornfix.sh corrected|original"; exit 2 ;;
esac
A=analysis$SUF
cd "$R"
echo "E10_DORNFIX_JOB_START mode=$SUF LABEL_DIR=$LABEL_DIR job=${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
for t in qwen__c0_original qwen__c1_mask qwen__c2_shuffle gemma4__c0_original gemma4__c1_mask gemma4__c2_shuffle; do
  [ -f "raw/done__$t.jsonl" ] || { echo "E10_DORNFIX_JOB_FAIL missing raw/done__$t.jsonl"; exit 1; }
done
"$PY" $C/e10_analyze.py --raw raw --out $A || { echo "E10_DORNFIX_JOB_FAIL analyze"; exit 1; }
"$PY" $C/e10_independent_check.py --raw raw --analysis $A | tee $A/independent_check.log || { echo "E10_DORNFIX_JOB_FAIL check"; exit 1; }
grep -q E10_CHECK_OK $A/independent_check.log || { echo "E10_DORNFIX_JOB_FAIL check"; exit 1; }
echo "E10_DORNFIX_JOB_OK mode=$SUF $(date -u +%FT%TZ)"

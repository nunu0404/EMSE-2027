#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix re-scoring of E3 (CPU only, no inference). Submit from the run folder:
#   bash ${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4/code/post/dornfix/dornfix_job.sh
# 1. identity run: original labels -> *_dornfix_original, compared value by value with the existing outputs
# 2. corrected run: corrected labels -> *_dornfix
# 3. copied independent check (e3_supplement.py recount) runs inside each chain; dornfix_check.py on both
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
L=${REPRO_ROOT}/labels_dorn_corrected
P=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
echo "DORNFIX_JOB_START $(date -u +%FT%TZ) host=$(hostname) python=$P"
sha256sum $L/E3_scoring_ONLY.csv $L/original/E3_scoring_ONLY.csv $D/../../scoring_ONLY.csv
rc=0
LABEL_DIR=$L/original DORNFIX_SUFFIX=_dornfix_original bash $D/code/post/dornfix/final_chain_job.sh || rc=1
$P $D/code/post/dornfix/dornfix_compare.py || rc=1
LABEL_DIR=$L/original DORNFIX_SUFFIX=_dornfix_original $P $D/code/post/dornfix/dornfix_check.py || rc=1
LABEL_DIR=$L DORNFIX_SUFFIX=_dornfix bash $D/code/post/dornfix/final_chain_job.sh || rc=1
LABEL_DIR=$L DORNFIX_SUFFIX=_dornfix $P $D/code/post/dornfix/dornfix_check.py || rc=1
grep -h "SUPPLEMENT_OK\|SUPPLEMENT_MISMATCH" $D/analysis_supplement_dornfix_original/validation.log $D/analysis_supplement_dornfix/validation.log
grep -h "DORNFIX_CHECK" $D/analysis_plus_dornfix_original/dornfix_check.log $D/analysis_plus_dornfix/dornfix_check.log
echo "DORNFIX_JOB_END rc=$rc $(date -u +%FT%TZ)"

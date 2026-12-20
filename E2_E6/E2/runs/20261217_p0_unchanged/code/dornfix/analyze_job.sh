#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Dorn-Java re-scoring (code/dornfix/): identity run on the original labels, then the corrected labels.
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
D=${REPRO_ROOT}/E2_E6/E2/runs/20261217_p0_unchanged
L=${REPRO_ROOT}/labels_dorn_corrected
$PY $D/code/test_e2.py || exit 1
for spec in "$L/original _dornfix_original" "$L _dornfix"; do
  set -- $spec
  LABEL_DIR=$1 $PY $D/code/dornfix/e2_analyze.py --suffix $2 --parser strict || exit 1
  LABEL_DIR=$1 $PY $D/code/dornfix/e2_analyze.py --suffix $2 --parser lenient || exit 1
  LABEL_DIR=$1 $PY $D/code/dornfix/e2_independent_check.py $2 || exit 1
done
$PY $D/code/dornfix/compare_identity.py $D || exit 1
echo ANALYZE_JOB_OK

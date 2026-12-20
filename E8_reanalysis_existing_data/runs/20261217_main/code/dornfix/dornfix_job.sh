#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix job (new file): identity run on the original labels, then the corrected run; independent check after each.
set -euo pipefail
D=${REPRO_ROOT}/E8_reanalysis_existing_data/runs/20261217_main/code/dornfix
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
echo "== identity run"
LABEL_DIR=${REPRO_ROOT}/labels_dorn_corrected/original OUT_SUFFIX=_dornfix_original JAVA_BASELINE=package bash $D/analyze_job.sh
LABEL_DIR=${REPRO_ROOT}/labels_dorn_corrected/original OUT_SUFFIX=_dornfix_original JAVA_BASELINE=package $PY $D/e8_independent_check.py
$PY $D/compare_identity.py
echo "== corrected run"
LABEL_DIR=${REPRO_ROOT}/labels_dorn_corrected OUT_SUFFIX=_dornfix JAVA_BASELINE=refit_corrected bash $D/analyze_job.sh
LABEL_DIR=${REPRO_ROOT}/labels_dorn_corrected OUT_SUFFIX=_dornfix JAVA_BASELINE=refit_corrected $PY $D/e8_independent_check.py
echo DORNFIX_JOB_OK

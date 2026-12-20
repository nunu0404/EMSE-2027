#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix copy: the caller sets LABEL_DIR, OUT_SUFFIX (_dornfix | _dornfix_original) and JAVA_BASELINE (package | refit_corrected)
: "${LABEL_DIR:?LABEL_DIR not set}" "${OUT_SUFFIX:?OUT_SUFFIX not set}" "${JAVA_BASELINE:?JAVA_BASELINE not set}"
export LABEL_DIR OUT_SUFFIX JAVA_BASELINE
export PYTHONDONTWRITEBYTECODE=1
${PYTHON:-python3} ${REPRO_ROOT}/E8_reanalysis_existing_data/runs/20261217_main/code/dornfix/e8_analyze.py
echo E8_JOB_END

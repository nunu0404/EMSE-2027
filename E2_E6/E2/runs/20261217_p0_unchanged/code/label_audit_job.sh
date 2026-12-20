#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
${PYTHON:-python3} ${REPRO_ROOT}/E2_E6/E2/runs/20261217_p0_unchanged/code/e2_label_position_audit.py "$@"; echo "LABEL_AUDIT_JOB_END rc=$?"

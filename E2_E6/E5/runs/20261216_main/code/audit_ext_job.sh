#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Addendum A: processor audit for the two extension models, then the extension analysis.
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PYTHON:-python3}
D=${REPRO_ROOT}/E2_E6/E5/runs/20261216_main
$PY $D/code/e5_audit.py processor qwen3 && $PY $D/code/e5_audit.py processor internvl3_5 && bash $D/code/analyze_ext_job.sh
echo AUDIT_EXT_JOB_END

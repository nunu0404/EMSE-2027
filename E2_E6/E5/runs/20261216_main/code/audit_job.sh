#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU job: file/pixel audit, then processor audit for both models (host side: the Qwen snapshot is host-only)
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PYTHON:-python3}
D=${REPRO_ROOT}/E2_E6/E5/runs/20261216_main
$PY $D/code/e5_audit.py files
$PY $D/code/e5_audit.py processor qwen
PYTHONPATH=${REPRO_ROOT}/E1_text_vs_image/env/gemma4_tf5161 $PY $D/code/e5_audit.py processor gemma4
echo AUDIT_JOB_END

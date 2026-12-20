#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
${PYTHON:-python3} ${REPRO_ROOT}/E9_self_legibility/runs/20261219_internvl3_5/code/e9x_preproc_check.py; echo "E9X_PREPROC_END rc=$?"

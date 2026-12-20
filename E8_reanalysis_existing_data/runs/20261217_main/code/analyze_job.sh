#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1
${PYTHON:-python3} ${REPRO_ROOT}/E8_reanalysis_existing_data/runs/20261217_main/code/e8_analyze.py
echo E8_JOB_END

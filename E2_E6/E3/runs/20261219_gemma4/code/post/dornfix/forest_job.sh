#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix copy: runs code/dornfix/e3_forest.py (needs --out; optional --java-target FILE)
export PYTHONDONTWRITEBYTECODE=1
${PYTHON:-python3} ${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4/code/post/dornfix/e3_forest.py "$@"; echo "FOREST_JOB_END rc=$?"

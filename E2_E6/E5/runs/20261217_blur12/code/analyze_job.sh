#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1
D=${REPRO_ROOT}/E2_E6/E5/runs/20261217_blur12
${PYTHON:-python3} $D/code/e5b_analyze.py --parser strict && ${PYTHON:-python3} $D/code/e5b_analyze.py --parser lenient > /dev/null && echo E5B_JOB_OK

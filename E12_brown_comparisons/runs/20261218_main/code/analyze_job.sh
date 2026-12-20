#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
set -uo pipefail
RUN=${REPRO_ROOT}/E12_brown_comparisons/runs/20261218_main
PY=${PYTHON:-python3}
cd "$RUN"
"$PY" code/e12_freeze.py || { echo E12_ANALYZE_JOB_FAIL freeze; exit 1; }
"$PY" code/e12_analyze.py || { echo E12_ANALYZE_JOB_FAIL analyze; exit 1; }
"$PY" code/e12_independent_check.py | tee analysis/independent_check.log
grep -q INDEPENDENT_CHECK_OK analysis/independent_check.log && echo E12_ANALYZE_JOB_OK || echo E12_ANALYZE_JOB_FAIL check

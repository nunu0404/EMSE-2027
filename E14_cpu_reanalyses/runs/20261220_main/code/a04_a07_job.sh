#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E14 A04 + A07 (CPU): analyses, then the independent check. Success = all three markers in the job log.
set -euo pipefail
D=${REPRO_ROOT}/E14_cpu_reanalyses/runs/20261220_main
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
unset E14_SMOKE_B E14_SMOKE_OUT E14_CHECK_ANALYSIS
cd "$D"
echo "host $(hostname) start $(date -u +%FT%TZ)"
$PY code/a04_cues.py
$PY code/a07_mechanism.py
$PY code/check_a04_a07.py 2>&1 | tee analysis/A04/independent_check_a04_a07.log
cp analysis/A04/independent_check_a04_a07.log analysis/A07/independent_check_a04_a07.log
echo "end $(date -u +%FT%TZ)"
echo E14_A04_A07_JOB_OK

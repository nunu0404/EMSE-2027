#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E14 A01 / A03 / independent check. usage (CPU): bash code/a01_a03_job.sh a01|a03|check
# Markers: E14_A01_OK, E14_A03_OK, E14_CHECK_A01_A03_OK (printed by the scripts), E14_JOB_FAIL on error.
set -uo pipefail
D=${REPRO_ROOT}/E14_cpu_reanalyses/runs/20261220_main/code
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
echo "E14 job $1 start job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
case "$1" in
  a01)   $PY $D/a01_rq4_grid.py ;;
  a03)   $PY $D/a03_margin_strata.py ;;
  check) $PY $D/check_a01_a03.py ;;
  *) echo "usage: a01|a03|check"; exit 2 ;;
esac
rc=$?; [ $rc -eq 0 ] || echo "E14_JOB_FAIL $1 rc=$rc"
echo "E14 job $1 end $(date -u +%FT%TZ)"; exit $rc

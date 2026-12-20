#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: flips_job.sh <out_dir> <args...>
export PYTHONDONTWRITEBYTECODE=1
O=$1; shift
${PYTHON:-python3} ${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs/20261217_main/code/e7_flips.py --out $O "$@"
echo FLIPS_JOB_END

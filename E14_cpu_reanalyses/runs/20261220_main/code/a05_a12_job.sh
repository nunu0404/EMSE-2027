#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: a05_a12_job.sh <script.py> [args]  -- runs one E14 A05/A10/A11/A12 script on CPU
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
C=${REPRO_ROOT}/E14_cpu_reanalyses/runs/20261220_main/code
echo "E14_JOB_START $1 job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
${PYTHON:-python3} $C/"$@"
echo "E14_JOB_END $1 exit=$? $(date -u +%FT%TZ)"

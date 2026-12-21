#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: legibility_job.sh [raw_dir] [out_dir]   (CPU only, no inference)
export PYTHONDONTWRITEBYTECODE=1
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
${PYTHON:-python3} $D/code/post/e3_legibility.py --raw "${1:-$D/raw}" --out "${2:-$D/legibility}"; echo "LEGIBILITY_JOB_END rc=$?"

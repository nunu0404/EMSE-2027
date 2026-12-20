#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: self_strip_job.sh [raw_dir]
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "JOB_START self_strip $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
${PYTHON:-python3} ${REPRO_ROOT}/E2_E6/E3/runs/20261216_main/code/e3_self_strip.py --raw "${1:-${REPRO_ROOT}/E2_E6/E3/runs/20261216_main/raw}"
echo "JOB_EXIT self_strip rc=$? $(date -u +%FT%TZ)"

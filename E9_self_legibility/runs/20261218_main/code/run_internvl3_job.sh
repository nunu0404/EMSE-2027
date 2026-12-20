#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: run_internvl3_job.sh <jobs.jsonl> <out_dir> [gate_calls]
set -uo pipefail
ROOT=${REPRO_ROOT}
export HF_MODULES_CACHE=${REPRO_ROOT}/E9_self_legibility/runs/20261218_main/hf_modules
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "JOB_START internvl3 jobs=$1 job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader; nvidia-smi -L
${PYTHON:-python3} $ROOT/E9_self_legibility/runs/20261218_main/code/e9_run_internvl3.py --jobs "$1" --out "$2" ${3:+--gate $3}
RC=$?; echo "JOB_EXIT internvl3 rc=$RC $(date -u +%FT%TZ)"; exit $RC

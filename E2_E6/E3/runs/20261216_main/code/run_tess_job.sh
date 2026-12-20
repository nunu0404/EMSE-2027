#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: run_job.sh <out_dir> [extra e3_run.py args]
set -uo pipefail
OUT=$1; shift
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=${PYTHON:-python3}
echo "JOB_START e3 job=${SLURM_JOB_ID:-} host=$(hostname) cpus=$(nproc) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader; nvidia-smi -L
"$PY" ${REPRO_ROOT}/E2_E6/E3/runs/20261216_main/code/e3_run_tess.py --out "$OUT" "$@"
RC=$?
echo "JOB_EXIT e3 rc=$RC $(date -u +%FT%TZ)"
exit $RC

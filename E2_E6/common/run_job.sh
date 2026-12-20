#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: run_job.sh <model> <calls.jsonl> <out_dir>     (env: LIMIT=N optional)
# Runs one model over one calls file; same interpreter / library setup as the E1 jobs.
set -uo pipefail
MODEL=$1; CALLS=$2; OUT=$3
ROOT=${REPRO_ROOT}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=${PYTHON:-python3}
if [ "$MODEL" = gemma4 ]; then
  export PYTHONPATH="$ROOT/E1_text_vs_image/env/gemma4_tf5161${PYTHONPATH:+:$PYTHONPATH}"
fi
echo "JOB_START model=$MODEL calls=$CALLS job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader
nvidia-smi -L
"$PY" "$ROOT/E2_E6/common/run_calls.py" --model "$MODEL" --calls "$CALLS" --out "$OUT" ${LIMIT:+--limit $LIMIT}
RC=$?
echo "JOB_EXIT model=$MODEL calls=$CALLS rc=$RC $(date -u +%FT%TZ)"
exit $RC

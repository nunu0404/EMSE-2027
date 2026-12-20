#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E12 inference for three more judges (run 20261219_three_models): throughput pilot (first 40 calls per model),
# then the full 1,600 calls per model, then freeze.  All three models in one job = the same GPU slice.
# Same steps as ../../20261218_main/code/infer_job.sh with the model list as the only change.
# Resumable: run_calls.py skips finished call_ids.  Success marker: E12_INFER_OK.
set -uo pipefail
RUN=${REPRO_ROOT}/E12_brown_comparisons/runs/20261219_three_models
CALLS=$RUN/calls/e12_calls.jsonl
RJ=${REPRO_ROOT}/E2_E6/common/run_job.sh
PY=${PYTHON:-python3}
echo "E12_JOB_START job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader
cd "$RUN" && sha256sum --quiet -c logs/frozen_before_run.sha256 || { echo "E12_JOB_FAIL frozen files changed"; exit 1; }
for m in gemma4 gemma qwen3; do
  LIMIT=40 bash "$RJ" "$m" "$CALLS" "$RUN/raw" || { echo "E12_JOB_FAIL pilot $m"; exit 1; }
done
"$PY" "$RUN/code/e12_throughput.py" || { echo "E12_JOB_FAIL throughput"; exit 1; }
for m in gemma4 gemma qwen3; do
  bash "$RJ" "$m" "$CALLS" "$RUN/raw" || { echo "E12_JOB_FAIL main $m"; exit 1; }
done
"$PY" "$RUN/code/e12_freeze.py" && echo "E12_INFER_OK $(date -u +%FT%TZ)" || echo "E12_JOB_FAIL freeze"

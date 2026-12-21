#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E12 run 20261220_bfirst: inference for the label-order conditions, all five judges, one Slurm job on one 48 GB slice.
# 1) primary condition `bfirst` (P0, label B printed first) for the five models, then freeze it on its own
#    (raw/FROZEN_bfirst.json, marker E12B_PRIMARY_OK);
# 2) secondary conditions `p0plus_afirst` and `p0plus_bfirst` (P0+), five models, then freeze (marker E12B_INFER_OK).
# Same shared runner as runs 20261218_main and 20261219_three_models (E2_E6/common/run_job.sh). Resumable: run_calls.py
# skips finished call_ids. No throughput pilot (latency is known from the two earlier E12 runs).
set -uo pipefail
RUN=${REPRO_ROOT}/E12_brown_comparisons/runs/20261220_bfirst
RJ=${REPRO_ROOT}/E2_E6/common/run_job.sh
PY=${PYTHON:-python3}
MODELS="qwen internvl3_5 gemma4 gemma qwen3"
echo "E12B_JOB_START job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader; nvidia-smi -L
cd "$RUN" && sha256sum --quiet -c logs/frozen_before_run.sha256 || { echo "E12B_JOB_FAIL frozen files changed"; exit 1; }
for m in $MODELS; do
  bash "$RJ" "$m" "$RUN/calls/e12_bfirst_calls.jsonl" "$RUN/raw" || { echo "E12B_JOB_FAIL bfirst $m"; exit 1; }
done
"$PY" "$RUN/code/e12_freeze.py" bfirst && echo "E12B_PRIMARY_OK $(date -u +%FT%TZ)" || { echo "E12B_JOB_FAIL freeze bfirst"; exit 1; }
for cond in p0plus_afirst p0plus_bfirst; do
  for m in $MODELS; do
    bash "$RJ" "$m" "$RUN/calls/e12_${cond}_calls.jsonl" "$RUN/raw" || { echo "E12B_JOB_FAIL $cond $m"; exit 1; }
  done
done
"$PY" "$RUN/code/e12_freeze.py" p0plus_afirst p0plus_bfirst && echo "E12B_INFER_OK $(date -u +%FT%TZ)" || echo "E12B_JOB_FAIL freeze p0plus"

#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: worker24.sh <MIG-UUID>   takes conditions from ../20261217_main/calls/queue.txt (claim = mkdir), resumable;
# an interrupted condition keeps its claim directory: delete claims/<file>.claim to let a worker resume it.
R=${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs; O=$R/20261219_qwen3_24gb
export CUDA_VISIBLE_DEVICES=$1
while read -r f; do
  [ -f "$O/raw/done__$f" ] && continue
  mkdir "$O/claims/$f.claim" 2>/dev/null || continue
  echo "WORKER slice=$1 take=$f $(date -u +%FT%TZ)"
  if bash ${REPRO_ROOT}/E2_E6/common/run_job.sh qwen3 "$R/20261217_main/calls/$f" "$O/raw"; then
    touch "$O/raw/done__$f"
  else
    echo "WORKER_FAIL slice=$1 file=$f $(date -u +%FT%TZ)"; rmdir "$O/claims/$f.claim"; exit 1
  fi
done < $R/20261217_main/calls/queue.txt
echo "WORKER_END slice=$1 $(date -u +%FT%TZ)"

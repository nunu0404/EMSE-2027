#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: worker.sh <MIG-UUID>   Takes conditions from calls/queue.txt one at a time (claim = mkdir), resumable:
# an interrupted condition keeps its claim directory; delete claims/<file>.claim to let a worker resume it.
R=${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs/20261217_main
export CUDA_VISIBLE_DEVICES=$1
mkdir -p $R/claims
while read -r f; do
  [ -f "$R/raw/done__$f" ] && continue
  mkdir "$R/claims/$f.claim" 2>/dev/null || continue
  echo "WORKER slice=$1 take=$f $(date -u +%FT%TZ)"
  if bash ${REPRO_ROOT}/E2_E6/common/run_job.sh gemma4 "$R/calls/$f" "$R/raw"; then
    touch "$R/raw/done__$f"
  else
    echo "WORKER_FAIL slice=$1 file=$f $(date -u +%FT%TZ)"; rmdir "$R/claims/$f.claim"; exit 1
  fi
done < $R/calls/queue.txt
echo "WORKER_END slice=$1 $(date -u +%FT%TZ)"

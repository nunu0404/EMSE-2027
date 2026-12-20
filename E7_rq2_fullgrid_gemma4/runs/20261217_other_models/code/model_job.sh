#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: model_job.sh <model>   runs the 17 condition files in queue order on the allocated GPU
M=$1; R=${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs; O=$R/20261217_other_models/raw_$M; mkdir -p $O
while read -r f; do
  [ -f "$O/done__$f" ] && continue
  bash ${REPRO_ROOT}/E2_E6/common/run_job.sh $M "$R/20261217_main/calls/$f" "$O" || { echo "MODEL_JOB_FAIL $M $f"; exit 1; }
  touch "$O/done__$f"
done < $R/20261217_main/calls/queue.txt
echo "MODEL_JOB_DONE $M $(date -u +%FT%TZ)"

#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: main_loop.sh <internvl3|gemma4> <MIG-UUID>   restarts the resumable runner until it reports RUN_DONE (max 6 attempts)
R=${REPRO_ROOT}/E9_self_legibility/runs/20261218_main; M=$1; export CUDA_VISIBLE_DEVICES=$2
for a in 1 2 3 4 5 6; do
  echo "ATTEMPT $a $(date -u +%FT%TZ)"
  if [ $M = internvl3 ]; then bash $R/code/run_internvl3_job.sh $R/calls/main_internvl3.jsonl $R/raw
  else bash ${REPRO_ROOT}/E2_E6/common/run_job.sh gemma4 $R/calls/main_gemma4.jsonl $R/raw; fi
  grep -q "RUN_DONE" $R/logs/main_$M.log && { echo "LOOP_END done $(date -u +%FT%TZ)"; exit 0; }
  sleep 120
done; echo "LOOP_END gave_up $(date -u +%FT%TZ)"

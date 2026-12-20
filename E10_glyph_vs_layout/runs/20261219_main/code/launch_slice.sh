#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: launch_slice.sh <slice 0|1> <pid of the Qwen3 grid worker on that slice>
# Waits until the Qwen3 grid worker (E7 run 20261219_qwen3_24gb) on this 24 GB slice has ended with WORKER_END,
# then until the slice is free (>= 23,700 MiB free; an idle slice shows 23,967 of 24,192), then runs the E10 worker there.
R=${REPRO_ROOT}/E10_glyph_vs_layout/runs/20261219_main
Q3LOG=${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs/20261219_qwen3_24gb/logs/worker_slice$1.log
UUIDS=("${E10_GPU0:-0}" "${E10_GPU1:-1}")  # CUDA device ids of the two GPU slices
UUID=${UUIDS[$1]}; PID=$2
echo "LAUNCH_WAIT slice=$1 uuid=$UUID qwen3_worker_pid=$PID $(date -u +%FT%TZ)"
while [ -e /proc/$PID ] && grep -q worker24 /proc/$PID/cmdline 2>/dev/null; do sleep 120; done
if ! grep -q "WORKER_END" "$Q3LOG"; then
  echo "LAUNCH_ABORT slice=$1 Qwen3 grid worker stopped without WORKER_END $(date -u +%FT%TZ)"; tail -3 "$Q3LOG"; exit 1
fi
echo "QWEN3_WORKER_ENDED slice=$1 $(date -u +%FT%TZ)"
while :; do
  FREE=$(CUDA_VISIBLE_DEVICES=$UUID ${PYTHON:-python3} -c "import torch; f,t=torch.cuda.mem_get_info(); print(f>>20, t>>20)")
  echo "MEM slice=$1 free_total_mib=$FREE $(date -u +%FT%TZ)"
  [ "${FREE%% *}" -ge 23700 ] 2>/dev/null && break
  sleep 300
done
echo "LAUNCH_START slice=$1 $(date -u +%FT%TZ)"
exec bash "$R/code/worker24.sh" "$UUID"

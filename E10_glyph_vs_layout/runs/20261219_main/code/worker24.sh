#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: worker24.sh <CUDA device id>
# Takes (model, calls file) units from calls/queue.txt (claim = mkdir claims/<model>__<file>.claim), resumable.
# The two pilot units go first; a main unit is taken only after pilot/PILOT_OK exists (code/pilot_check.py).
# An interrupted unit keeps its claim directory: delete it to let a worker resume the unit.
R=${REPRO_ROOT}/E10_glyph_vs_layout/runs/20261219_main
PY=${PYTHON:-python3}
export CUDA_VISIBLE_DEVICES=$1
while read -r model f; do
  [ -z "$model" ] && continue
  tag="${model}__${f}"
  case $f in pilot*) out=$R/pilot/raw;; *) out=$R/raw;; esac
  [ -f "$out/done__$tag" ] && continue
  case $f in
    pilot*) ;;
    *) until [ -f "$R/pilot/PILOT_OK" ]; do
         [ -f "$R/pilot/PILOT_FAIL" ] && { echo "WORKER_STOP slice=$1 pilot check failed $(date -u +%FT%TZ)"; exit 1; }
         sleep 60
       done;;
  esac
  mkdir "$R/claims/$tag.claim" 2>/dev/null || continue
  echo "WORKER slice=$1 take=$tag $(date -u +%FT%TZ)"
  if bash ${REPRO_ROOT}/E2_E6/common/run_job.sh "$model" "$R/calls/$f" "$out" < /dev/null; then
    touch "$out/done__$tag"
    case $f in pilot*) "$PY" "$R/code/pilot_check.py" < /dev/null;; esac
  else
    echo "WORKER_FAIL slice=$1 unit=$tag $(date -u +%FT%TZ)"; rmdir "$R/claims/$tag.claim"; exit 1
  fi
done < "$R/calls/queue.txt"
echo "WORKER_END slice=$1 $(date -u +%FT%TZ)"

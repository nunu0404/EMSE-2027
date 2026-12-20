#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Protocol amendment 2. One GPU job of the split E9X run; two such jobs run at the same time (same model, settings and
# runner as code/run_job.sh). The pilot (60 calls) runs first in whichever job claims it; no main chunk starts before
# all pilot calls are written. Then each job takes the next unclaimed chunk of calls/chunks/queue.txt (claim = mkdir),
# runs it to the end (resumable by call id, up to 6 restarts, as in run_job.sh) and marks it done. A chunk claimed by
# a job that Slurm reports as ended is taken over. The job that finishes the last chunk merges the chunk outputs into
# raw/internvl3_5__main_internvl3_5.jsonl (code/e9x_merge.py).
R=${REPRO_ROOT}/E9_self_legibility/runs/20261219_internvl3_5
RUNJOB=${REPRO_ROOT}/E2_E6/common/run_job.sh
PY=${PYTHON:-python3}
ME=${SLURM_JOB_ID:-local$$}
C=$R/claims
echo "E9X_SPLIT_JOB_START job=$ME host_device: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
mkdir -p $C $R/raw_chunks
count() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
run_to_end() {  # <calls> <out_dir>
  local calls=$1 out=$2 stem want have a
  stem=$(basename "$calls" .jsonl); want=$(wc -l < "$calls")
  for a in 1 2 3 4 5 6; do
    have=$(count "$out/internvl3_5__$stem.jsonl")
    [ "$have" -ge "$want" ] && return 0
    echo "STAGE $stem attempt $a have=$have want=$want job=$ME $(date -u +%FT%TZ)"
    bash "$RUNJOB" internvl3_5 "$calls" "$out" < /dev/null
    sleep 30
  done
  have=$(count "$out/internvl3_5__$stem.jsonl"); [ "$have" -ge "$want" ]
}
finished() {  # true only if Slurm reports the job in a terminal state (unknown or unavailable -> false)
  local s; s=$(sacct -n -X -P -j "$1" -o State 2>/dev/null < /dev/null | head -1)
  case "$s" in COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE) return 0 ;; esac
  return 1
}
claim() {  # <name>: mkdir claim; or take over a claim whose owner job Slurm reports as ended
  local d=$C/$1.claim
  if mkdir "$d" 2>/dev/null; then echo "$ME" > "$d/owner"; return 0; fi
  local owner; owner=$(cat "$d/owner" 2>/dev/null)
  if [ -n "$owner" ] && [ "$owner" != "$ME" ] && finished "$owner" && mkdir "$d/takeover_from_$owner" 2>/dev/null; then
    echo "$ME" > "$d/owner"; echo "TAKEOVER $1 from=$owner job=$ME $(date -u +%FT%TZ)"; return 0
  fi
  return 1
}
# pilot
P=$R/calls/pilot_internvl3_5.jsonl
waited=0
until [ -f $C/pilot.done ]; do
  if claim pilot; then
    if run_to_end $P $R/pilot/raw; then
      touch $C/pilot.done; echo "E9X_STAGE_DONE pilot $(count $R/pilot/raw/internvl3_5__pilot_internvl3_5.jsonl) $(date -u +%FT%TZ)"
    else
      echo "E9X_STAGE_FAIL pilot job=$ME $(date -u +%FT%TZ)"; rm -rf $C/pilot.claim; exit 1
    fi
  else
    sleep 60; waited=$((waited + 60))
    [ $waited -ge 7200 ] && { echo "E9X_PILOT_WAIT_TIMEOUT job=$ME"; exit 1; }
  fi
done
# main chunks; two passes so that a chunk left by a stopped job is picked up
for pass in 1 2; do
  while read -r c; do
    [ -f $C/$c.done ] && continue
    claim "$c" || continue
    echo "TAKE $c job=$ME $(date -u +%FT%TZ)"
    if run_to_end $R/calls/chunks/$c $R/raw_chunks; then
      touch $C/$c.done; echo "CHUNK_DONE $c job=$ME $(date -u +%FT%TZ)"
    else
      echo "E9X_CHUNK_FAIL $c job=$ME $(date -u +%FT%TZ)"; rm -rf $C/$c.claim; exit 1
    fi
  done < $R/calls/chunks/queue.txt
done
n=$(grep -c . $R/calls/chunks/queue.txt); d=$(ls $C/*.jsonl.done 2>/dev/null | wc -l)
echo "E9X_SPLIT_WORKER_END job=$ME chunks_done=$d/$n $(date -u +%FT%TZ)"
if [ "$d" -eq "$n" ] && mkdir $C/merge 2>/dev/null; then
  $PY $R/code/e9x_merge.py || { echo "E9X_MERGE_FAIL"; exit 1; }
  echo "E9X_JOB_OK $(date -u +%FT%TZ)"
fi

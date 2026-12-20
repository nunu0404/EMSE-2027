#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# One GPU job: pilot (60 transcriptions), infrastructure gate, then the main run (2,208), resumable by call id.
# The runner is restarted up to 6 times if it stops before all calls are written (as in the E9 main run).
R=${REPRO_ROOT}/E9_self_legibility/runs/20261219_internvl3_5
RUNJOB=${REPRO_ROOT}/E2_E6/common/run_job.sh
echo "E9X_JOB_START job=${SLURM_JOB_ID:-} host_device: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
count() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
for stage in pilot main; do
  calls=$R/calls/${stage}_internvl3_5.jsonl; out=$R/raw; [ $stage = pilot ] && out=$R/pilot/raw
  want=$(wc -l < "$calls")
  for a in 1 2 3 4 5 6; do
    have=$(count "$out/internvl3_5__${stage}_internvl3_5.jsonl")
    [ "$have" -ge "$want" ] && break
    echo "STAGE $stage attempt $a have=$have want=$want $(date -u +%FT%TZ)"
    bash "$RUNJOB" internvl3_5 "$calls" "$out" < /dev/null
    sleep 30
  done
  have=$(count "$out/internvl3_5__${stage}_internvl3_5.jsonl")
  if [ "$have" -lt "$want" ]; then echo "E9X_STAGE_FAIL $stage have=$have want=$want $(date -u +%FT%TZ)"; exit 1; fi
  echo "E9X_STAGE_DONE $stage $have $(date -u +%FT%TZ)"
done
echo "E9X_JOB_OK $(date -u +%FT%TZ)"

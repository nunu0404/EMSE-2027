#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
D=${REPRO_ROOT}/E2_E6/E5/runs/20261216_main
for m in qwen3 gemma internvl3_5; do bash ${REPRO_ROOT}/E2_E6/common/run_job.sh $m $D/calls/e5_calls.jsonl $D/raw_ext48gb || { echo EXT48_FAIL $m; exit 1; }; done
echo "EXT48_DONE $(date -u +%FT%TZ)"

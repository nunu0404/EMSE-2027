#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
D=${REPRO_ROOT}/E2_E6/E5/runs
for m in gemma4 qwen; do bash ${REPRO_ROOT}/E2_E6/common/run_job.sh $m $D/20261217_gemma4_historical/calls/e5h_calls.jsonl $D/20261217_historical_other_models/raw || { echo RQ3H2_FAIL $m; exit 1; }; done
echo "RQ3H2_DONE $(date -u +%FT%TZ)"

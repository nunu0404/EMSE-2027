#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: analyze_job.sh <pilot|all>   (main: API models + the five open models, 10,000 replicates)
set -u
R=${REPRO_ROOT}/E13_frontier_api/runs/20261219_api3
PY=${PYTHON:-python3}
if [ "$1" = pilot ]; then
  $PY $R/code/e13_analyze.py --raw $R/pilot/raw --out $R/pilot/analysis --pilot --reps 2000 || { echo E13_ANALYZE_JOB_FAIL; exit 1; }
else
  $PY $R/code/e13_analyze.py --raw $R/raw --out $R/analysis --open qwen gemma4 qwen3 gemma internvl3_5 || { echo E13_ANALYZE_JOB_FAIL; exit 1; }
fi
echo E13_ANALYZE_JOB_OK

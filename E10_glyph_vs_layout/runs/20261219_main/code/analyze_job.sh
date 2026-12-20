#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU job after all six main units are done: analysis, then the independent check.
set -uo pipefail
R=${REPRO_ROOT}/E10_glyph_vs_layout/runs/20261219_main
PY=${PYTHON:-python3}
cd "$R"
echo "E10_ANALYZE_JOB_START job=${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
for t in qwen__c0_original qwen__c1_mask qwen__c2_shuffle gemma4__c0_original gemma4__c1_mask gemma4__c2_shuffle; do
  [ -f "raw/done__$t.jsonl" ] || { echo "E10_ANALYZE_JOB_FAIL missing raw/done__$t.jsonl"; exit 1; }
done
"$PY" code/e10_analyze.py --raw raw --out analysis || { echo "E10_ANALYZE_JOB_FAIL analyze"; exit 1; }
"$PY" code/e10_independent_check.py --raw raw --analysis analysis | tee analysis/independent_check.log || { echo "E10_ANALYZE_JOB_FAIL check"; exit 1; }
grep -q E10_CHECK_OK analysis/independent_check.log || { echo "E10_ANALYZE_JOB_FAIL check"; exit 1; }
echo "E10_ANALYZE_JOB_OK $(date -u +%FT%TZ)"

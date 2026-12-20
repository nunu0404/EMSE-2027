#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; export REPRO_ROOT  # package root
# full analysis chain (CPU). usage: bash jobs/analyze_job.sh
cd ${REPRO_ROOT}/E1_text_vs_image
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
echo "JOB_START e1-analyze $(date -u +%FT%TZ)"
$PY code/e1_analyze.py; echo "ANALYZE rc=$?"
$PY code/e1_replay_audit.py; echo "REPLAY_AUDIT rc=$?"
$PY code/e1_report.py; echo "REPORT rc=$?"
echo "JOB_EXIT e1-analyze $(date -u +%FT%TZ)"

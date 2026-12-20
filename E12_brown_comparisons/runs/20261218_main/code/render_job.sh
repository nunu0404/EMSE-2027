#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
set -euo pipefail
cd ${REPRO_ROOT}/E12_brown_comparisons/runs/20261218_main
echo "[render_job] host=$(hostname) start=$(date -u +%FT%TZ) python=${PYTHON:-python3}"
${PYTHON:-python3} code/e12_render.py verify
${PYTHON:-python3} code/e12_render.py render
echo "RENDER_JOB_OK $(date -u +%FT%TZ)"

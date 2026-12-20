#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU job: render mask / shuffle images and run the automatic layout checks.
set -uo pipefail
cd ${REPRO_ROOT}/E10_glyph_vs_layout/runs/20261219_main
echo "RENDER_JOB_START job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
${PYTHON:-python3} -c "import PIL, numpy, pygments; print('pillow', PIL.__version__, 'numpy', numpy.__version__, 'pygments', pygments.__version__)"
${PYTHON:-python3} code/e10_render.py
echo "RENDER_JOB_EXIT rc=$? $(date -u +%FT%TZ)"

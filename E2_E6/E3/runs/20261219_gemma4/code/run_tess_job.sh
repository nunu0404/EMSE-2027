#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E3 Gemma4 run, job 2 of 2 (one 48 GB slice, 8 cores): the Tesseract route with the repeated `source` route
# (amendment 4 of the Qwen2.5 run), 900 pairs, 3 repeats, into raw_tess/.  Resumable.  Success marker: E3G_TESS_OK.
set -uo pipefail
ROOT=${REPRO_ROOT}
R=$ROOT/E2_E6/E3/runs/20261219_gemma4
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT/E1_text_vs_image/env/gemma4_tf5161${PYTHONPATH:+:$PYTHONPATH}"
echo "E3G_TESS_JOB_START job=${SLURM_JOB_ID:-} host=$(hostname) cpus=$(nproc) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader; nvidia-smi -L
cd "$R" && sha256sum --quiet -c logs/frozen_before_run.sha256 || { echo "E3G_JOB_FAIL frozen files changed"; exit 1; }
ok=0
for attempt in 1 2 3; do
  "$PY" "$R/code/e3_run_tess.py" --out "$R/raw_tess" --routes tess,source && { ok=1; break; }
  echo "E3G_TESS_RETRY attempt=$attempt $(date -u +%FT%TZ)"; sleep 60
done
[ $ok = 1 ] && echo "E3G_TESS_OK $(date -u +%FT%TZ)" || { echo "E3G_JOB_FAIL tess"; exit 1; }

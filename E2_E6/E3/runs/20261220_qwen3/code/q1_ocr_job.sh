#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Amendment Q1: rerun routes rapid, easy, easy_pre of one repeat on a Slurm 48 GB slice (8 cores), unchanged runner.
# usage: q1_ocr_job.sh <repeat 1|2>   Success marker: E3Q_Q1_REP_DONE <rep>
set -uo pipefail
R=${REPRO_ROOT}/E2_E6/E3/runs/20261220_qwen3
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
REP=${1:?repeat}
echo "E3Q_Q1_START rep=$REP job=${SLURM_JOB_ID:-} host=$(hostname) cpus=$(nproc) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader; nvidia-smi -L
cd "$R" && sha256sum --quiet -c logs/frozen_before_run.sha256 && sha256sum --quiet -c logs/amendment_Q1_before_run.sha256 || { echo "E3Q_JOB_FAIL frozen files changed"; exit 1; }
"$PY" -c "import cv2, rapidocr_onnxruntime, easyocr; print('OCR_IMPORT_OK cv2', cv2.__version__)" || { echo "E3Q_JOB_FAIL ocr import"; exit 1; }
ok=0
for attempt in 1 2 3; do
  "$PY" "$R/code/e3_run_split.py" --out "$R/raw_rep$REP" --only-repeat "$REP" --routes rapid,easy,easy_pre && { ok=1; break; }
  echo "E3Q_UNIT_RETRY rep$REP attempt=$attempt $(date -u +%FT%TZ)"; sleep 60
done
[ $ok = 1 ] && echo "E3Q_Q1_REP_DONE $REP $(date -u +%FT%TZ)" || { echo "E3Q_JOB_FAIL q1 rep$REP"; exit 1; }

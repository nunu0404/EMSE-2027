#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Amendment Q1: merge (code/e3_merge_reps_q1.py) + self_strip pass on the new raw/ (Slurm 48 GB slice). Marker: E3Q_MAIN_OK
set -uo pipefail
R=${REPRO_ROOT}/E2_E6/E3/runs/20261220_qwen3
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$R" && sha256sum --quiet -c logs/amendment_Q1_before_run.sha256 || { echo "E3Q_JOB_FAIL frozen files changed"; exit 1; }
nvidia-smi -L
"$PY" "$R/code/e3_merge_reps_q1.py" || { echo "E3Q_JOB_FAIL merge"; exit 1; }
echo "E3Q_STAGE_DONE main $(date -u +%FT%TZ)"
"$PY" "$R/code/e3_self_strip.py" --raw "$R/raw" | tail -3
grep -q . "$R/raw/self_strip_manifest.json" 2>/dev/null || { echo "E3Q_JOB_FAIL self_strip"; exit 1; }
echo "E3Q_MAIN_OK $(date -u +%FT%TZ)"

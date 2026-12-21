#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: analyze_job.sh [raw_dir] [out_dir] [extra args]   (CPU job; needs the Qwen2.5-VL tokenizer)
RUN=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
RAW=${1:-$RUN/raw}; OUT=${2:-$RUN/analysis}; shift 2 2>/dev/null
echo "JOB_START e3-analyze $(date -u +%FT%TZ)"
${PYTHON:-python3} "$RUN/code/post/e3_analyze.py" --raw "$RAW" --out "$OUT" "$@"
echo "JOB_EXIT e3-analyze rc=$? $(date -u +%FT%TZ)"

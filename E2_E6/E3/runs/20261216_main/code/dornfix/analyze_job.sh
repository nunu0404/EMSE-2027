#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: analyze_job.sh raw_dir out_dir [extra args]   (needs the Qwen2.5-VL tokenizer in the Hugging Face cache)
# dornfix copy: runs code/dornfix/e3_analyze.py; LABEL_DIR must be set; raw_dir and out_dir have no default
RUN=${REPRO_ROOT}/E2_E6/E3/runs/20261216_main
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
: "${LABEL_DIR:?LABEL_DIR not set}"
RAW=${1:?raw_dir}; OUT=${2:?out_dir}; shift 2
echo "JOB_START e3-analyze $(date -u +%FT%TZ) LABEL_DIR=$LABEL_DIR"
${PYTHON:-python3} "$RUN/code/dornfix/e3_analyze.py" --raw "$RAW" --out "$OUT" "$@"
echo "JOB_EXIT e3-analyze rc=$? $(date -u +%FT%TZ)"

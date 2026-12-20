#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: a10_probe_job.sh <model_key>  -- processor-only probe of the 17 grid conditions (CPU, local processor files)
R=${REPRO_ROOT}; E=$R/E14_cpu_reanalyses/runs/20261220_main
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=
export HF_MODULES_CACHE=$E/analysis/A10/probe/.hf_modules
[ "$1" = gemma4 ] && export PYTHONPATH=$R/E1_text_vs_image/env/gemma4_tf5161   # Gemma4 library overlay, as in the audit job
echo "E14_JOB_START probe $1 job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
${PYTHON:-python3} $E/code/a10_probe_grid.py "$1"
echo "E14_JOB_END probe $1 exit=$? $(date -u +%FT%TZ)"

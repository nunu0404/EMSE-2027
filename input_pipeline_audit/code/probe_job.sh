#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; export REPRO_ROOT  # package root
R=${REPRO_ROOT}; export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=
export HF_MODULES_CACHE=$R/E9_self_legibility/runs/20261218_main/hf_modules
P=${PYTHON:-python3}
$P $R/input_pipeline_audit/code/probe_inputs.py qwen3 gemma internvl3_5 ministral phi
PYTHONPATH=$R/E1_text_vs_image/env/gemma4_tf5161 $P $R/input_pipeline_audit/code/probe_inputs.py gemma4
echo PROBE_JOB_END

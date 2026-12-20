#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: run_job.sh <model> <replay|text|image> [order] [subset]
set -uo pipefail
MODEL=$1; MODE=$2; ORDER=${3:-}; SUBSET=${4:-pilot}
E1=${REPRO_ROOT}/E1_text_vs_image
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=${PYTHON:-python3}
if [ "$MODEL" = gemma4 ]; then
  # The August Gemma-4 environment (transformers 5.16.1, tokenizers 0.23.1,
  # safetensors 0.8.0 over the miniconda base) lost its pyvenv.cfg on 2026-12-10.
  # The same three pinned packages were reinstalled (pip --no-deps --target) under
  # E1/env and are overlaid on the miniconda base.
  export PYTHONPATH="$E1/env/gemma4_tf5161${PYTHONPATH:+:$PYTHONPATH}"
fi
echo "E1_JOB_START model=$MODEL mode=$MODE order=$ORDER subset=$SUBSET job=${SLURM_JOB_ID:-} host=$(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
"$PY" -c 'import sys,torch,transformers;import tokenizers,safetensors;print("PY",sys.executable,torch.__version__,transformers.__version__,tokenizers.__version__,safetensors.__version__)'
cd "$E1"
if [ "$MODE" = replay ]; then "$PY" code/e1_run.py --model "$MODEL" --mode replay ${E1_TAG:+--tag $E1_TAG}
else "$PY" code/e1_run.py --model "$MODEL" --mode "$MODE" --order "$ORDER" --subset "$SUBSET" ${E1_LIMIT:+--limit $E1_LIMIT}; fi
RC=$?
echo "E1_JOB_EXIT model=$MODEL mode=$MODE order=$ORDER subset=$SUBSET rc=$RC $(date -u +%FT%TZ)"
exit $RC

#!/usr/bin/env bash
# usage: run.sh <smoke n or 0> <model> [<model> ...]
R=$(cd "$(dirname "$0")/.." && pwd); N=$1; shift
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi -L; D=$R/logs; [ "$N" != 0 ] && D=$R/smoke
for M in "$@"; do
  P=""; [ "$M" = gemma4 ] && P=$R/../../../E1_text_vs_image/env/gemma4_tf5161
  PYTHONPATH=$P "${PYTHON:-python3}" $R/code/run_tm.py --model $M --smoke $N $EXTRA > $D/$M.log 2>&1; echo "$M rc=$? $(tail -1 $D/$M.log)"
done

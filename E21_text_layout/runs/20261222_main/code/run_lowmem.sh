#!/usr/bin/env bash
# usage: run_lowmem.sh <log dir> <runner options> -- <model> [...]
R=$(cd "$(dirname "$0")/.." && pwd); D=$1; shift; O=(); while [ "$1" != -- ]; do O+=("$1"); shift; done; shift
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
for M in "$@"; do P=""; [ "$M" = gemma4 ] && P=$R/../../../E1_text_vs_image/env/gemma4_tf5161
  PYTHONPATH=$P "${PYTHON:-python3}" $R/code/run_tm_lowmem.py --model $M "${O[@]}" >> $R/$D/$M.lowmem.log 2>&1; echo "$M rc=$? $(tail -1 $R/$D/$M.lowmem.log)"
done

#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: run_job.sh <model_key> <pilot|all> <concurrency> <max_usd>
# Keys: read from ~/.config/e13_api/keys.env (created with setup/set_keys.sh, mode 600); never printed.
set -u
R=${REPRO_ROOT}/E13_frontier_api/runs/20261219_api3
MODEL=$1; SUBSET=$2; CONC=$3; MAXUSD=$4
KEYS=$HOME/.config/e13_api/keys.env
echo "host $(hostname) $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} model $MODEL subset $SUBSET"
if [ ! -f "$KEYS" ]; then echo "E13_JOB_FAIL no key file $KEYS"; exit 1; fi
if [ "$(stat -c %a "$KEYS")" != "600" ]; then echo "E13_JOB_FAIL key file mode is not 600"; exit 1; fi
set +x
source "$KEYS"
case $MODEL in
  opus55|haiku55) unset OPENAI_API_KEY; [ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "E13_JOB_FAIL ANTHROPIC_API_KEY not set"; exit 1; } ;;
  sol62) unset ANTHROPIC_API_KEY; [ -n "${OPENAI_API_KEY:-}" ] || { echo "E13_JOB_FAIL OPENAI_API_KEY not set"; exit 1; } ;;
esac
if [ "$SUBSET" = pilot ]; then OUT=$R/pilot/raw; else OUT=$R/raw; fi
${PYTHON:-python3} $R/code/run_api.py --model "$MODEL" --subset "$SUBSET" --out "$OUT" \
  --concurrency "$CONC" --max-usd "$MAXUSD"
rc=$?
echo "E13_JOB_EXIT $rc"

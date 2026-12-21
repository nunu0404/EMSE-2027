#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E3 Gemma4 run, job 1 of 2 (one 48 GB slice, 8 cores): pilot (40 pairs, 1 repeat, six routes) -> technical gate
# -> main run (900 pairs, six routes, 3 repeats) -> self_strip pass.  Resumable: submit the same command again;
# the runner skips finished (repeat, route, pair) keys.  Success marker: E3G_MAIN_OK.
set -uo pipefail
ROOT=${REPRO_ROOT}
R=$ROOT/E2_E6/E3/runs/20261219_gemma4
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# same library overlay as E1 and every Gemma4 job of the shared runner (E2_E6/common/run_job.sh)
export PYTHONPATH="$ROOT/E1_text_vs_image/env/gemma4_tf5161${PYTHONPATH:+:$PYTHONPATH}"
echo "E3G_JOB_START job=${SLURM_JOB_ID:-} host=$(hostname) cpus=$(nproc) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader; nvidia-smi -L
cd "$R" && sha256sum --quiet -c logs/frozen_before_run.sha256 || { echo "E3G_JOB_FAIL frozen files changed"; exit 1; }

# 1. pilot (not part of the results); skipped when a complete pilot exists
if ! grep -q '"status": "complete"' pilots/p1/manifest.json 2>/dev/null; then
  "$PY" "$R/code/e3_run.py" --out "$R/pilots/p1" --repeats 1 --limit-pairs 40 || { echo "E3G_JOB_FAIL pilot"; exit 1; }
fi
"$PY" "$R/code/pilot_gate.py" "$R/pilots/p1" || { echo "E3G_JOB_FAIL pilot gate"; exit 1; }
echo "E3G_STAGE_DONE pilot $(date -u +%FT%TZ)"

# 2. main run, up to 3 attempts (a resumed route is flagged `resumed_route` by the runner)
ok=0
for attempt in 1 2 3; do
  "$PY" "$R/code/e3_run.py" --out "$R/raw" && { ok=1; break; }
  echo "E3G_MAIN_RETRY attempt=$attempt $(date -u +%FT%TZ)"; sleep 60
done
[ $ok = 1 ] || { echo "E3G_JOB_FAIL main"; exit 1; }
echo "E3G_STAGE_DONE main $(date -u +%FT%TZ)"

# 3. self_strip sensitivity pass (amendment 2 of the Qwen2.5 run)
"$PY" "$R/code/e3_self_strip.py" --raw "$R/raw" | tail -3
grep -q . "$R/raw/self_strip_manifest.json" 2>/dev/null || { echo "E3G_JOB_FAIL self_strip"; exit 1; }
echo "E3G_MAIN_OK $(date -u +%FT%TZ)"

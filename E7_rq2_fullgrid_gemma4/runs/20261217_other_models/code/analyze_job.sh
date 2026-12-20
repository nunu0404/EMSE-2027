#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# usage: analyze_job.sh <model> [<model> ...]   -> analysis/ + flips
set -u
R=${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs
O=$R/20261217_other_models; PY=${PYTHON:-python3}
declare -A N=([qwen]="Qwen2.5-VL-7B" [gemma4]="Gemma4-12B" [internvl3_5]="InternVL3.5-8B" [gemma]="Gemma-3-12B" [qwen3]="Qwen3-VL-8B")
E7=(); for m in "$@"; do d=$O/raw_$m; [ "$m" = qwen3 ] && d=$R/20261219_qwen3_24gb/raw; E7+=("${N[$m]}=$d"); done   # Addendum 3
$PY $O/code/e7b_analyze.py --out $O/analysis --models "$@" || { echo E7B_JOB_FAIL analyze; exit 1; }
for p in lenient strict; do
  $PY $R/20261217_main/code/e7_flips.py --out $O/analysis/flips_$p --parser $p --e7 "${E7[@]}" || { echo E7B_JOB_FAIL flips_$p; exit 1; }
done
$PY $O/code/e7b_independent_check.py --models "$@" || { echo E7B_JOB_FAIL check; exit 1; }
echo E7B_JOB_OK $(date -u +%FT%TZ)

#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Re-scoring with the corrected Dorn-Java labels (../../../../labels_dorn_corrected/README.md).
# usage: analyze_job_dornfix.sh corrected|original <model> [<model> ...]
#   corrected: LABEL_DIR=labels_dorn_corrected          -> analysis_dornfix/ (+ flips_*), report_dornfix/
#   original:  LABEL_DIR=labels_dorn_corrected/original -> analysis_dornfix_original/, report_dornfix_original/
#              (identity test: must equal analysis/ and report/ of code/analyze_job.sh run with the same models;
#               compare with code/dornfix/compare_identity.py)
# Five models (after all grids are complete):
#   bash $PWD/code/dornfix/analyze_job_dornfix.sh corrected qwen gemma4 internvl3_5 gemma qwen3
# Success marker: E7B_DORNFIX_JOB_OK in the job output
set -uo pipefail
R=${REPRO_ROOT}/E7_rq2_fullgrid_gemma4/runs
O=$R/20261217_other_models; C=$O/code/dornfix; PY=${PYTHON:-python3}
L=${REPRO_ROOT}/labels_dorn_corrected
case "${1:-}" in
  corrected) export LABEL_DIR=$L; SUF=_dornfix ;;
  original)  export LABEL_DIR=$L/original; SUF=_dornfix_original ;;
  *) echo "usage: analyze_job_dornfix.sh corrected|original <model> ..."; exit 2 ;;
esac
shift
A=$O/analysis$SUF
echo "E7B_DORNFIX_JOB_START mode=$SUF LABEL_DIR=$LABEL_DIR models=$* job=${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
declare -A N=([qwen]="Qwen2.5-VL-7B" [gemma4]="Gemma4-12B" [internvl3_5]="InternVL3.5-8B" [gemma]="Gemma-3-12B" [qwen3]="Qwen3-VL-8B")
E7=(); for m in "$@"; do d=$O/raw_$m; [ "$m" = qwen3 ] && d=$R/20261219_qwen3_24gb/raw; E7+=("${N[$m]}=$d"); done   # Addendum 3
$PY $C/e7b_analyze.py --out $A --models "$@" || { echo E7B_DORNFIX_JOB_FAIL analyze; exit 1; }
for p in lenient strict; do
  $PY $C/e7_flips.py --out $A/flips_$p --parser $p --e7 "${E7[@]}" || { echo E7B_DORNFIX_JOB_FAIL flips_$p; exit 1; }
done
$PY $C/e7b_independent_check.py --analysis $A --models "$@" | tee $A/independent_check.log || { echo E7B_DORNFIX_JOB_FAIL check; exit 1; }
grep -q E7B_CHECK_OK $A/independent_check.log || { echo E7B_DORNFIX_JOB_FAIL check; exit 1; }
$PY $C/e7b_tables.py $A $O/report$SUF || { echo E7B_DORNFIX_JOB_FAIL tables; exit 1; }
echo "E7B_DORNFIX_JOB_OK mode=$SUF $(date -u +%FT%TZ)"

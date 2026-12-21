#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix forest refit for E3 (CPU only; no VLM/OCR inference; the forest is never trained on transcripts).
#   bash ${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4/code/post/dornfix/dornfix_rf_job.sh
# 1. gate: refit with the ORIGINAL Java target -> forest_dornfix_original/, forest_plus_dornfix_original/,
#    supplement with original labels on them -> analysis_supplement_dornfix_rf_original/ (all must equal the archived outputs)
# 2. corrected: refit with the corrected Dorn-Java target -> forest_dornfix/, forest_plus_dornfix/,
#    supplement with corrected labels on them -> analysis_supplement_dornfix_rf/
# 3. comparisons (dornfix_rf_compare.py); the cross-check with the realigned refits of the Qwen2.5 run (dornfix_rf_crosscheck.py) is not copied
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
L=${REPRO_ROOT}/labels_dorn_corrected
P=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
echo "DORNFIX_RF_JOB_START $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc) sklearn=$($P -c 'import sklearn;print(sklearn.__version__)')"
rc=0
FJ=$D/code/post/dornfix/forest_job.sh
bash $FJ run --raw $D/raw      --out $D/forest_dornfix_original      --java-target $L/original/snippets_552_with_human_ratings.csv
bash $FJ run --raw $D/raw_tess --out $D/forest_plus_dornfix_original --java-target $L/original/snippets_552_with_human_ratings.csv --routes tess
bash $FJ run --raw $D/raw      --out $D/forest_dornfix               --java-target $L/snippets_552_with_human_ratings.csv
bash $FJ run --raw $D/raw_tess --out $D/forest_plus_dornfix          --java-target $L/snippets_552_with_human_ratings.csv --routes tess
DORNFIX_SUFFIX=_dornfix_original DORNFIX_FOREST_SUFFIX=_dornfix_original DORNFIX_OUT=analysis_supplement_dornfix_rf_original $P $D/code/post/dornfix/e3_supplement.py || rc=1
DORNFIX_SUFFIX=_dornfix DORNFIX_FOREST_SUFFIX=_dornfix DORNFIX_OUT=analysis_supplement_dornfix_rf $P $D/code/post/dornfix/e3_supplement.py || rc=1
$P $D/code/post/dornfix/dornfix_rf_compare.py || rc=1
echo "DORNFIX_RF_JOB_END rc=$rc $(date -u +%FT%TZ)"

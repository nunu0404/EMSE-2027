#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU chain: default analysis again (must equal analysis/), merged analysis with post hoc routes, Tesseract legibility
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
export PYTHONDONTWRITEBYTECODE=1
${PYTHON:-python3} $D/code/post/e3_merge_extra.py
EX=""; [ -s $D/raw/self_strip_calls.jsonl ] && EX="self_strip"; [ -s $D/raw_tess/pair_calls.jsonl ] && EX="${EX:+$EX,}tess"
bash $D/code/post/analyze_job.sh $D/raw $D/analysis_recheck
for f in summary.csv contrasts.csv per_repeat.csv; do cmp $D/analysis/$f $D/analysis_recheck/$f && echo "SAME $f"; done
bash $D/code/post/analyze_job.sh $D/derived_plus $D/analysis_plus --extra-routes "$EX"
bash $D/code/post/legibility_job.sh $D/raw_tess $D/legibility_tess
echo POST_EXTRA_END

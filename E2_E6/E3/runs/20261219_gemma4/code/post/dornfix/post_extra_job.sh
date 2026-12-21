#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU chain: default analysis again (must equal analysis$DORNFIX_SUFFIX/), merged analysis with post hoc routes.
# dornfix copy: derived_plus/ is used as it is (e3_merge_extra.py is label-free and not re-run);
# the Tesseract legibility data set is label-free and not re-run.  Needs LABEL_DIR and DORNFIX_SUFFIX.
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
: "${LABEL_DIR:?}" "${DORNFIX_SUFFIX:?}"
S=$DORNFIX_SUFFIX
export PYTHONDONTWRITEBYTECODE=1
EX=""; [ -s $D/raw/self_strip_calls.jsonl ] && EX="self_strip"; [ -s $D/raw_tess/pair_calls.jsonl ] && EX="${EX:+$EX,}tess"
bash $D/code/post/dornfix/analyze_job.sh $D/raw $D/analysis_recheck$S
for f in summary.csv contrasts.csv per_repeat.csv; do cmp $D/analysis$S/$f $D/analysis_recheck$S/$f && echo "SAME $f"; done
bash $D/code/post/dornfix/analyze_job.sh $D/derived_plus $D/analysis_plus$S --extra-routes "$EX"
echo POST_EXTRA_END

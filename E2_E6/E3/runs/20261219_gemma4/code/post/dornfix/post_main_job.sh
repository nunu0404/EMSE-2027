#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU chain after the main run: main analysis.
# dornfix copy: legibility data set and forest baseline are not re-run (they never read human labels);
# needs LABEL_DIR and DORNFIX_SUFFIX; writes analysis$DORNFIX_SUFFIX/
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
: "${LABEL_DIR:?}" "${DORNFIX_SUFFIX:?}"
bash $D/code/post/dornfix/analyze_job.sh $D/raw $D/analysis$DORNFIX_SUFFIX
echo POST_MAIN_END

#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# CPU chain after the main run: legibility data set, forest baseline, main analysis
D=${REPRO_ROOT}/E2_E6/E3/runs/20261216_main
bash $D/code/legibility_job.sh
bash $D/code/forest_job.sh run
bash $D/code/analyze_job.sh
echo POST_MAIN_END

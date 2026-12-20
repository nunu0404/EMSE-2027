#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# dornfix copy: needs LABEL_DIR and DORNFIX_SUFFIX; runs every label-dependent CPU analysis into *$DORNFIX_SUFFIX folders
D=${REPRO_ROOT}/E2_E6/E3/runs/20261216_main
: "${LABEL_DIR:?}" "${DORNFIX_SUFFIX:?}"
bash $D/code/dornfix/post_main_job.sh && bash $D/code/dornfix/post_extra_job.sh && bash $D/code/dornfix/supplement_job.sh; echo "FINAL_CHAIN_END rc=$?"

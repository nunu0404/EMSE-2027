#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
D=${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4
bash $D/code/post/post_extra_job.sh && bash $D/code/post/supplement_job.sh; echo "FINAL_CHAIN_END rc=$?"

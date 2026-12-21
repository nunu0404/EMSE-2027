#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
set -euo pipefail
cd ${REPRO_ROOT}/E14_cpu_reanalyses/runs/20261221_reduction
sha256sum -c logs/frozen_before_run.sha256 logs/amendment_1_before_rerun.sha256 logs/amendment_2_before_run.sha256
python3 -I code/extra.py
echo E14R_EXTRA_JOB_OK

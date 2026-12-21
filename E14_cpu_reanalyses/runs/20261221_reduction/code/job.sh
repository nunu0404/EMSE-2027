#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
set -euo pipefail
R=${REPRO_ROOT}/E14_cpu_reanalyses/runs/20261221_reduction
cd $R
sha256sum -c logs/frozen_before_run.sha256 logs/amendment_1_before_rerun.sha256
python3 -I code/reduce.py
python3 -I code/check.py
echo E14R_JOB_OK

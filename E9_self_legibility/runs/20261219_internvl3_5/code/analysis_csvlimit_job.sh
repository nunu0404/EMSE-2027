#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Added after the freeze (2026-12-20). Reruns the unchanged code/analyze_job.sh and code/dornfix/dornfix_job.sh with
# code/csvlimit/ on PYTHONPATH (csv field limit raised, see code/csvlimit/sitecustomize.py). The first analysis job
# stopped in the independent check on one 137,302-character transcript; its analysis/ output is kept in
# logs/analysis_first_run.sha256 for the identity check of the rerun.
R=${REPRO_ROOT}/E9_self_legibility/runs/20261219_internvl3_5
export PYTHONPATH="$R/code/csvlimit${PYTHONPATH:+:$PYTHONPATH}"
cd "$R" || exit 1
bash "$R/code/analyze_job.sh" || exit 1
(cd "$R" && sha256sum -c --quiet logs/analysis_first_run.sha256) && echo "E9X_RERUN_IDENTICAL_ANALYSIS" || echo "E9X_RERUN_ANALYSIS_DIFFERS"
grep -q E9X_CHECK_OK "$R/analysis/independent_check.log" || { echo "E9X_CSVLIMIT_JOB_FAIL check"; exit 1; }
bash "$R/code/dornfix/dornfix_job.sh"

#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
${PYTHON:-python3} ${REPRO_ROOT}/E9_self_legibility/runs/20261218_main/code/e9_independent_check.py; echo "E9_CHECK_JOB_END rc=$?"

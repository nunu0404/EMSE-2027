#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PYTHON:-python3}
$PY ${REPRO_ROOT}/E2_E6/E5/runs/20261217_historical_other_models/code/rq3h5_analyze.py; echo "RQ3H5_RC=$?"
# E5 extension on 48 GB: processor audit for Gemma-3 (others exist), analysis, independent check
D=${REPRO_ROOT}/E2_E6/E5/runs/20261216_main
[ -f $D/audit/processor_audit_gemma.csv ] || $PY $D/code/e5_audit.py processor gemma
A="--raw $D/raw_ext48gb --out $D/analysis_ext48gb --models qwen3,gemma,internvl3_5"
$PY $D/code/e5_analyze.py $A --parser strict && $PY $D/code/e5_analyze.py $A --parser lenient && echo ANALYZE_EXT48_OK
echo ALL_END

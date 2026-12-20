#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# label audit (3 token families that glue the first label), replication vs E1, analysis (strict + lenient), independent check
D=${REPRO_ROOT}/E2_E6/E2/runs/20261217_p0_unchanged
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
for m in qwen qwen3 internvl3_5; do bash $D/code/label_audit_job.sh $m; done
$PY $D/code/e2p0_replication_check.py; echo "REPL_RC=$?"
bash $D/code/analyze_job.sh
$PY $D/code/e2_independent_check.py; echo "INDEP_RC=$?"
echo ALL_CHECKS_END

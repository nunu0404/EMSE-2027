#!/usr/bin/env bash
# Recompute the analyses of this run on a CPU from the shipped files (first: bash benchmarks/fetch_benchmarks.sh).
#   bash run_all.sh            # all steps, one after another
#   bash run_all.sh java c1 ...  # chosen steps: java c1 c2 c3c4 plain g1 j recount
set -uo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); PY=${PYTHON:-python3}; cd "$R" || exit 1
export PYTHONDONTWRITEBYTECODE=1
fail=0
step(){ local n=$1; shift; echo "E15_STEP $n start $(date -u +%FT%TZ)"; "$@"; local rc=$?; echo "E15_STEP $n rc=$rc $(date -u +%FT%TZ)"; [ $rc -eq 0 ] || fail=1; }
java(){ $PY code/j_candidates.py && $PY code/j_samples.py && $PY code/j_calls.py; }
[ $# -gt 0 ] || set -- java c1 c2 c3c4 plain g1 j recount
for s in "$@"; do
  case $s in
    java) step java java;;                                                   # snippets, images, ratings, samples, calls
    c1) step c1 bash code/c1_job.sh;;                                        # agreement and coverage
    c2) step c2 bash code/c2_job.sh;;                                        # mean-bias removal
    c3c4) step c3c4 bash code/c3c4_job.sh;;                                  # rater split-half; width reversals
    plain) step plain $PY code/c1c2_recount_plain.py;;                       # after c1 and c2
    g1) step g1 $PY code/g1_analyze.py analysis/G1_repeats_prompt_width;;    # repeated requests, prompt x width
    j) step j $PY code/j_analyze.py analysis/J2_java_selection;;             # after java
    recount) step recount $PY code/recount_gpu.py analysis/G1_repeats_prompt_width analysis/J2_java_selection analysis/G2_recount;;
    *) echo "unknown step $s"; exit 2;;
  esac
done
[ $fail -eq 0 ] && echo "E15_RUN_ALL_OK" || { echo "E15_RUN_ALL_FAILED"; exit 1; }

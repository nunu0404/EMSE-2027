#!/bin/bash
# Source forest: fits, tables, second computation, sensitivity.  NP = processes per step (default 4).
cd "$(dirname "$0")" || exit 1; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NP="${NP:-4}"; mkdir -p logs; fail=0
python3 -B code/forest.py > logs/forest.log 2>&1 && python3 -B code/analyze.py > logs/analyze.log 2>&1 || { cat logs/forest.log logs/analyze.log; echo RQ3A_FOREST_FAILED; exit 1; }
declare -A job; python3 -B code/check.py > logs/check.log 2>&1 & job[check]=$!
for k in S1 S2 S3 S5 S6; do python3 -B code/sensitivity.py $k > logs/$k.log 2>&1 & job[$k]=$!; done
if [ -n "$SKLEARN_180" ]; then PYTHONPATH="$SKLEARN_180" python3 -B code/sensitivity.py S4 > logs/S4.log 2>&1 & job[S4]=$!; else echo "S4 skipped (SKLEARN_180 not set)"; fi
for k in "${!job[@]}"; do wait ${job[$k]} && tail -n 1 logs/$k.log || { echo "$k FAILED"; tail -n 5 logs/$k.log; fail=1; }; done
[ $fail = 0 ] && echo RQ3A_FOREST_ALL_OK || { echo RQ3A_FOREST_FAILED; exit 1; }

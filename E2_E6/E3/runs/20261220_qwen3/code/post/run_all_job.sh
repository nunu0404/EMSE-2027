#!/usr/bin/env bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Post-run CPU chain of E3 run 20261220_qwen3 (judge Qwen3-VL-8B): checks and analysis of protocol sections 5 and 6.
# CPU only, no inference. Submit after the main run (merge + self_strip) and the Tesseract run have finished:
#   bash ${REPRO_ROOT}/E2_E6/E3/runs/20261220_qwen3/code/post/run_all_job.sh
# Steps (each judged by the markers in its own log, never by exit codes alone; stops at the first failing step):
#   0 frozen analysis code (logs/analysis_code_before_results.sha256) and no output folder exists yet
#   1 precheck_raw.py             raw/ (split merge), self_strip, raw_tess/ complete
#   2 ocr_identity_check.py       OCR transcripts vs 20261216_main, byte for byte (a difference is reported, not a failure)
#   3 post_main_job.sh            legibility/, forest/, analysis/                               (original labels)
#   4 final_chain_job.sh          derived_plus/, analysis_recheck/ (== analysis/), analysis_plus/, legibility_tess/,
#                                 forest_plus/, analysis_supplement/                            (original labels)
#   5 dornfix/dornfix_job.sh      *_dornfix_original (must equal step 3-4 outputs) and *_dornfix (corrected labels)
#   6 dornfix/dornfix_rf_job.sh   forest refits with original (gate) and corrected Dorn-Java targets
#   7 forest_vs_reference_check.py  forest predictions equal the other runs' where the input text is the same
#   8 compare_with_qwen25.py      side by side + paired differences vs each other judge, original and corrected labels
# Full step logs: post_logs/<step>.log (gzipped when large). Final marker: E3_POST_ALL_OK or E3_POST_ALL_FAIL.
set -uo pipefail
R=${REPRO_ROOT}/E2_E6/E3/runs/20261220_qwen3
C=$R/code/post
P=${PYTHON:-python3}
REFS="${REPRO_ROOT}/E2_E6/E3/runs/20261216_main ${REPRO_ROOT}/E2_E6/E3/runs/20261219_gemma4"
export PYTHONDONTWRITEBYTECODE=1
LOGD=$R/post_logs
echo "E3_POST_ALL_START run=20261220_qwen3 job=${SLURM_JOB_ID:-} host=$(hostname) cpus=$(nproc) $(date -u +%FT%TZ)"

fail() { echo "E3_POST_ALL_FAIL $* $(date -u +%FT%TZ)"; exit 1; }

# ---------------------------------------------------------------- step 0
cd "$R" || fail "no run folder"
sha256sum --quiet -c logs/analysis_code_before_results.sha256 || fail "analysis code differs from logs/analysis_code_before_results.sha256"
OUTS="post_logs ocr_identity legibility legibility_tess forest forest_plus derived_plus"
for b in analysis analysis_recheck analysis_plus analysis_supplement; do OUTS="$OUTS $b ${b}_dornfix_original ${b}_dornfix"; done
OUTS="$OUTS forest_dornfix_original forest_plus_dornfix_original forest_dornfix forest_plus_dornfix"
OUTS="$OUTS analysis_supplement_dornfix_rf_original analysis_supplement_dornfix_rf"
for ref in $REFS; do OUTS="$OUTS forest_vs_$(basename $ref) comparison_vs_$(basename $ref)"; done
for o in $OUTS; do [ -e "$R/$o" ] && fail "output folder $o exists already (move it away before a rerun)"; done
mkdir -p "$LOGD"
echo "STEP_OK 0_frozen_code_and_clean_outputs"

BAD=0; NAME=""
run_step() {  # run_step <name> <command ...>: full output to post_logs/<name>.log, filtered tail to stdout
  NAME=$1; shift; BAD=0
  echo "=== STEP_START $NAME $(date -u +%FT%TZ)"
  "$@" > "$LOGD/$NAME.log" 2>&1
  echo "--- $NAME command exit $? $(date -u +%FT%TZ); last lines without library warnings:"
  grep -av "sklearn.utils.parallel.delayed\|^  warnings.warn(\|libtinfo.so.6: no version information" "$LOGD/$NAME.log" | tail -n 40
}
need() {  # need <exact count> <fixed string>: the marker must occur exactly that many times in the step log
  local c; c=$(grep -acF -- "$2" "$LOGD/$NAME.log")
  if [ "$c" -eq "$1" ]; then echo "ok   $NAME: '$2' x$c"; else echo "MISS $NAME: '$2' x$c (need $1)"; BAD=1; fi
}
forbid() {  # forbid <fixed string>
  local c; c=$(grep -acF -- "$1" "$LOGD/$NAME.log")
  if [ "$c" -eq 0 ]; then echo "ok   $NAME: no '$1'"; else echo "MISS $NAME: '$1' x$c (must be absent)"; BAD=1; fi
}
end_step() {
  [ "$(stat -c%s "$LOGD/$NAME.log")" -gt 20000000 ] && gzip -f "$LOGD/$NAME.log"
  [ "$BAD" = 0 ] && echo "STEP_OK $NAME" || fail "step $NAME"
}

# ---------------------------------------------------------------- step 1
run_step 1_precheck_raw $P $C/precheck_raw.py
need 1 "PRECHECK_OK"; forbid "PRECHECK_FAIL"; end_step

# ---------------------------------------------------------------- step 2
run_step 2_ocr_identity $P $C/ocr_identity_check.py
c=$(grep -acE "^OCR_IDENTITY_(OK|DIFF)" "$LOGD/$NAME.log"); [ "$c" -eq 1 ] || { echo "MISS $NAME: OCR_IDENTITY_OK/DIFF"; BAD=1; }
forbid "OCR_IDENTITY_ERROR"; grep -a "^OCR_IDENTITY_" "$LOGD/$NAME.log"; end_step

# ---------------------------------------------------------------- step 3
run_step 3_post_main bash $C/post_main_job.sh
need 1 "LEGIBILITY_OK rows=6048"; need 1 "LEGIBILITY_JOB_END rc=0"; need 1 "FOREST_RUN_OK"; need 1 "FOREST_JOB_END rc=0"
need 1 "E3_ANALYZE_DONE"; need 1 "JOB_EXIT e3-analyze rc=0"; need 1 "POST_MAIN_END"; forbid "Traceback"; end_step

# ---------------------------------------------------------------- step 4
run_step 4_final_chain bash $C/final_chain_job.sh
need 1 "MERGE_OK main=16200 self_strip=2700 tess=2700 source_repeat=2700"
need 1 "SAME summary.csv"; need 1 "SAME contrasts.csv"; need 1 "SAME per_repeat.csv"
need 2 "E3_ANALYZE_DONE"; need 2 "JOB_EXIT e3-analyze rc=0"; need 1 "LEGIBILITY_OK rows=1512"; need 1 "LEGIBILITY_JOB_END rc=0"
need 1 "FOREST_RUN_OK"; need 1 "SUPPLEMENT_OK"; need 1 "SUPPLEMENT_JOB_END rc=0"; need 1 "FINAL_CHAIN_END rc=0"
forbid "SUPPLEMENT_MISMATCH"; forbid "Traceback"; end_step

# ---------------------------------------------------------------- step 5
run_step 5_dornfix bash $C/dornfix/dornfix_job.sh
need 2 "FINAL_CHAIN_END rc=0"; need 6 "E3_ANALYZE_DONE"; need 6 "JOB_EXIT e3-analyze rc=0"
need 2 "SAME summary.csv"; need 2 "SAME contrasts.csv"; need 2 "SAME per_repeat.csv"
need 1 "IDENTITY PASS"; need 4 "DORNFIX_CHECK_OK"; need 4 "SUPPLEMENT_OK"; need 1 "DORNFIX_JOB_END rc=0"
forbid "IDENTITY FAIL"; forbid "DORNFIX_CHECK_FAIL"; forbid "SUPPLEMENT_MISMATCH"; forbid "Traceback"; end_step

# ---------------------------------------------------------------- step 6
run_step 6_dornfix_rf bash $C/dornfix/dornfix_rf_job.sh
need 4 "FOREST_RUN_OK"; need 4 "FOREST_JOB_END rc=0"; need 2 "SUPPLEMENT_OK"; need 1 "RF_GATE_PASS"
need 1 "RF_CORRECTED_PASS"; need 1 "DORNFIX_RF_JOB_END rc=0"; forbid "RF_GATE_FAIL"; forbid "RF_CORRECTED_FAIL"
forbid "Traceback"; end_step

# ---------------------------------------------------------------- step 7
for ref in $REFS; do
  run_step 7_forest_vs_$(basename $ref) $P $C/forest_vs_reference_check.py --ref $ref
  need 1 "FOREST_REF_OK"; forbid "FOREST_REF_FAIL"; forbid "Traceback"; end_step
done

# ---------------------------------------------------------------- step 8
for ref in $REFS; do
  for F in analysis_plus analysis_plus_dornfix; do
    run_step 8_compare_$(basename $ref)_$F $P $C/compare_with_qwen25.py --ref $ref --folder $F
    need 1 "COMPARE_OK"; forbid "COMPARE_FAIL"; forbid "Traceback"; end_step
  done
done

echo "E3_POST_ALL_OK run=20261220_qwen3 $(date -u +%FT%TZ)"

#!/usr/bin/env bash
# usage: submit_stage.sh <stage-file>   lines: "<model> <text|image> <AB|BA> <pilot|all>"
# Runs jobs/run_job.sh once per line, one line after another, on this machine's GPU (one 48 GB GPU or slice per
# job in the original runs). The authors submitted each line as a separate batch job (Slurm), at most 12 queued at a
# time; the script and its arguments are the same. Finished calls are skipped, so a stage can be restarted.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
while read -r model mode order subset; do
  [ -z "$model" ] && continue
  echo "$(date -u +%FT%TZ) start $model $mode $order $subset"
  bash jobs/run_job.sh "$model" "$mode" "$order" "$subset" < /dev/null || echo "$(date -u +%FT%TZ) FAILED $model $mode $order $subset"
done < "$1"
echo "STAGE_DONE $1 $(date -u +%FT%TZ)"
